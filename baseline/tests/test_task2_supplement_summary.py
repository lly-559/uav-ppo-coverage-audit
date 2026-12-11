"""Hand-calculated statistics and portable, tamper-evident run fixtures."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class SupplementSummaryTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.summarize_task2_supplement"),
                             "The supplementary-run summarizer is not implemented")
        return importlib.import_module("scripts.summarize_task2_supplement")

    def rows(self):
        plan = {"scene_seeds": [10010, 10011], "policy_seeds": [20003, 20004, 20005],
                "training_seeds": [42, 142, 242], "initialization_seeds": [342, 442, 542]}
        rows = []
        def add(kind, group, mode, value, training=None, initialization=None, policy=None, offset=.02):
            job = f"{kind}-{group}-{training}-{initialization}-{mode}-{policy}"
            for scene, shift in zip(plan["scene_seeds"], (-offset, offset)):
                rows.append({"job_id": job, "kind": kind, "group": group, "action_mode": mode,
                             "training_seed": training, "initialization_seed": initialization,
                             "policy_seed": policy, "scene_seed": scene,
                             "acs": value + shift, "fairness": value + shift})
        for group in ("mean", "attention", "mean_no_neighbors", "attention_no_neighbors"):
            for seed, det, sampled in ((42, .1, .3), (142, .2, .5), (242, .3, .7)):
                add("trained", group, "deterministic", det, training=seed)
                for policy, shift in zip(plan["policy_seeds"], (-.05, 0, .05)):
                    add("trained", group, "sampled", sampled + shift, training=seed, policy=policy)
        for group in ("mean", "attention"):
            for seed, value in ((342, .2), (442, .4), (542, .6)):
                for policy, shift in zip(plan["policy_seeds"], (-.02, 0, .02)):
                    add("untrained", group, "sampled", value + shift,
                        initialization=seed, policy=policy, offset=.01)
        for policy, value in zip(plan["policy_seeds"], (.3, .4, .5)):
            add("uniform_random", "uniform_random", "uniform_random", value, policy=policy, offset=.03)
        add("greedy", "greedy", "deterministic_rule", .4, offset=.2)
        return rows, plan

    def test_nested_training_initialization_policy_and_scene_dispersion_stay_separate(self):
        rows, plan = self.rows()
        result = self.api().aggregate_scores(rows, plan)
        by_key = {(r["kind"], r["group"], r["action_mode"]): r for r in result["group_scores"]}
        for key, mean, std, axis in (
            (("trained", "mean", "sampled"), .5, .2, "training_seed"),
            (("untrained", "mean", "sampled"), .4, .2, "initialization_seed"),
            (("uniform_random", "uniform_random", "uniform_random"), .4, .1, "policy_seed"),
            (("greedy", "greedy", "deterministic_rule"), .4, np.sqrt(.08), "scene_seed"),
        ):
            actual = by_key[key]
            self.assertAlmostEqual(actual["acs_mean"], mean)
            self.assertAlmostEqual(actual["acs_std"], std)
            self.assertEqual(actual["replicate_axis"], axis)
        self.assertEqual(by_key["trained", "mean", "sampled"]["replicate_count"], 3)

    def test_execution_delta_pairs_the_same_training_model_not_independent_controls(self):
        rows, plan = self.rows()
        result = self.api().aggregate_scores(rows, plan)
        mean = [r for r in result["paired_training_deltas"] if r["group"] == "mean"]
        self.assertEqual([r["training_seed"] for r in mean], [42, 142, 242])
        np.testing.assert_allclose([r["acs_delta"] for r in mean], [.2, .3, .4])
        self.assertTrue(all("initialization_seed" not in r for r in mean))
        delta = result["paired_group_deltas"][0]
        self.assertAlmostEqual(delta["acs_delta_mean"], .3)
        self.assertAlmostEqual(delta["acs_delta_std_across_training_seeds"], .1)
        independent = result["independent_control_differences"][0]
        self.assertAlmostEqual(independent["acs_trained_minus_untrained"], .1)
        self.assertEqual(independent["comparison"], "independent populations; no seed pairing")

    def test_order_does_not_change_statistics_and_duplicate_or_missing_rows_fail(self):
        rows, plan = self.rows()
        api = self.api()
        self.assertEqual(api.aggregate_scores(rows, plan), api.aggregate_scores(rows[::-1], plan))
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                api.aggregate_scores(bad, plan)

    def test_protocol_smoke_and_incomplete_formal_runs_cannot_be_reported(self):
        api = self.api()
        formal = self.plan(smoke=False)
        api.validate_protocol(formal)
        for key, value in (("job_count", 69), ("scene_episode_count", 1399),
                           ("eligible_for_report", False), ("training_steps_added", 1)):
            bad = copy.deepcopy(formal)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                api.validate_protocol(bad)
        smoke = self.plan(smoke=True)
        with self.assertRaisesRegex(ValueError, "smoke"):
            api.validate_protocol(smoke)
        api.validate_protocol(smoke, allow_smoke=True)

    def plan(self, smoke):
        from scripts.run_task2_supplement import GROUPS
        training = [42] if smoke else [42, 142, 242]
        policies = [20003] if smoke else [20003, 20004, 20005]
        initializations = [342] if smoke else [342, 442, 542]
        scenes = [10010] if smoke else list(range(10010, 10030))
        jobs = []
        def add(kind, group, mode, train=None, initialization=None, policy=None):
            label = f"train{train}" if train is not None else (
                f"init{initialization}" if initialization is not None else "no-training")
            name = f"{kind}-{group}-{label}-{mode}"
            if policy is not None:
                name += f"-policy{policy}"
            model = {"emb_dim": 32, "extractor": "attention" if group.startswith("attention") else "mean",
                     "use_neighbors": not group.endswith("no_neighbors")}
            config = {"env": {"max_steps": 3 if smoke else 256, "map_size": 10.},
                      "model": model, "agent": {"gamma": .99}}
            if kind == "greedy":
                config = {"env": config["env"], "policy": {"type": "least_covered_nearest"}}
            jobs.append({"id": name, "kind": kind, "group": group, "training_seed": train,
                         "initialization_seed": initialization, "policy_seed": policy, "action_mode": mode,
                         "scene_seeds": scenes, "training_steps_added": 0, "device": "cpu", "config": config,
                         "checkpoint": "/old/server/model.pt" if kind == "trained" else None,
                         "checkpoint_sha256": "frozen" if kind == "trained" else None,
                         "job_dir": f"/old/server/jobs/{name}", "output_dir": f"/old/server/jobs/{name}/evaluation"})
        for group in GROUPS:
            for seed in training:
                add("trained", group, "deterministic", train=seed)
                for policy in policies:
                    add("trained", group, "sampled", train=seed, policy=policy)
        add("greedy", "greedy", "deterministic_rule")
        for group in ("mean", "attention"):
            for seed in initializations:
                for policy in policies:
                    add("untrained", group, "sampled", initialization=seed, policy=policy)
        for policy in policies:
            add("uniform_random", "uniform_random", "uniform_random", policy=policy)
        return {"schema_version": 1, "training_steps_added": 0, "smoke": smoke,
                "eligible_for_report": not smoke, "scene_seeds": scenes, "policy_seeds": policies,
                "training_seeds": training, "initialization_seeds": initializations,
                "job_count": len(jobs), "scene_episode_count": len(jobs) * len(scenes),
                "output_dir": "/old/server", "jobs": jobs, "provenance": {"source_sha256": {}}}

    def write_fixture(self, root, *, smoke=True):
        """Synthetic complete files; no environment simulation or real results."""
        root = Path(root)
        root.mkdir()
        plan = self.plan(smoke)
        def write(path, payload):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        status = {"status": "complete", "planned_jobs": len(plan["jobs"]),
                  "completed_jobs": [], "training_steps_added": 0,
                  "eligible_for_report": not smoke}
        for job in plan["jobs"]:
            directory = root / "jobs" / job["id"]
            output = directory / "evaluation"
            output.mkdir(parents=True)
            steps = job["config"]["env"]["max_steps"]
            counts = np.column_stack((np.arange(steps+1), np.arange(steps+1)//2))
            rates = counts[-1] / steps
            acs = float(rates.mean())
            fairness = float(rates.sum()**2 / (2*np.square(rates).sum()))
            success = np.diff(counts, axis=0).astype(bool)[:,None,:]
            episodes = []
            for seed in plan["scene_seeds"]:
                filename = f"trajectory_seed_{seed}.npz"
                np.savez_compressed(output / filename, seed=np.asarray(seed),
                    positions_m=np.full((steps+1,1,2),5.), energy_j=(1000-np.arange(steps+1))[:,None],
                    coverage_count=counts, poi_positions_m=np.array([[2.,2.],[8.,8.]]),
                    physical_coverage=np.ones((steps,1,2),dtype=bool), communication_success=success)
                episodes.append({"seed":seed,"acs":acs,"fairness":fairness,"steps":steps,
                    "min_remaining_energy_j":1000.-steps,"any_uav_depleted":False,
                    "trajectory_file":filename,"trajectory_sha256":self.hash(output/filename)})
            checkpoint = {"sha256":"frozen"} if job["kind"] == "trained" else None
            policy = None
            if job["kind"] == "untrained":
                (directory/"initialized.pt").write_bytes(b"synthetic initialized weights")
                checkpoint = {"sha256":self.hash(directory/"initialized.pt")}
            if job["kind"] in ("untrained","uniform_random"):
                policy={"training_seed":None,"training_steps":0,"initialization_seed":job["initialization_seed"]}
            payload={"checkpoint":checkpoint,"evaluation_config":job["config"],
                "training_config_from_checkpoint":job["config"] if job["kind"]=="trained" else None,
                "evaluation":{"seeds":job["scene_seeds"],"action_mode":job["action_mode"],
                              "policy_seed":job["policy_seed"],"max_steps":steps,"device":"cpu"},
                "episodes":episodes,"summary":{"acs_mean":acs,"fairness_mean":fairness},"policy":policy}
            write(output/"evaluation.json",payload)
            digest=self.hash(output/"evaluation.json")
            completed={"id":job["id"],"evaluation_sha256":digest,"trajectory_count":len(episodes)}
            status["completed_jobs"].append(completed)
            write(directory/"worker-verification.json",{k:v for k,v in completed.items() if k!="id"})
            write(directory/"process.json",{"exit_code":0})
            write(root/"job-specs"/(job["id"]+".json"),job)
        write(root/"plan.json",plan)
        write(root/"status.json",status)
        self.manifest(root)
        return root

    @staticmethod
    def hash(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def manifest(self,root):
        root=Path(root)
        content={"sha256":{p.relative_to(root).as_posix():self.hash(p) for p in sorted(root.rglob('*'))
                           if p.is_file() and p.name!='artifact-manifest.json'},"manifest_excludes_itself":True}
        (root/'artifact-manifest.json').write_text(json.dumps(content),encoding='utf-8')

    def test_downloaded_run_is_relocated_by_job_id_and_smoke_remains_ineligible(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'downloaded')
            result=api.analyze_run(root,allow_smoke=True)
            self.assertFalse(result['summary']['eligible_for_report'])
            self.assertEqual(len(result['evaluation_scenes']),12)
            self.assertEqual(len(result['trajectory_diagnostics']),12)
            self.assertAlmostEqual(result['group_scores'][0]['acs_mean'],2/3)

    def test_manifest_detects_corrupt_unrelated_artifact_and_omitted_files(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'run')
            (root/'job-specs'/next((root/'job-specs').iterdir()).name).write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'checksum'):
                api.analyze_run(root,allow_smoke=True)
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'run')
            (root/'unmanifested.txt').write_text('extra',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'manifest'):
                api.analyze_run(root,allow_smoke=True)

    def test_recomputed_metrics_detect_false_scores_even_after_rehashing(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'run')
            job=self.plan(True)['jobs'][0]
            path=root/'jobs'/job['id']/'evaluation/evaluation.json'
            payload=json.loads(path.read_text())
            payload['episodes'][0]['acs']=.99
            path.write_text(json.dumps(payload),encoding='utf-8')
            status=json.loads((root/'status.json').read_text())
            status['completed_jobs'][0]['evaluation_sha256']=self.hash(path)
            (root/'status.json').write_text(json.dumps(status),encoding='utf-8')
            verification=root/'jobs'/job['id']/'worker-verification.json'
            v=json.loads(verification.read_text());v['evaluation_sha256']=self.hash(path)
            verification.write_text(json.dumps(v),encoding='utf-8')
            self.manifest(root)
            with self.assertRaisesRegex(ValueError,'Recomputed'):
                api.analyze_run(root,allow_smoke=True)

    def test_failed_process_and_manifest_path_escape_are_rejected(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'run')
            job=self.plan(True)['jobs'][0]
            (root/'jobs'/job['id']/'process.json').write_text('{"exit_code":1}',encoding='utf-8')
            self.manifest(root)
            with self.assertRaisesRegex(ValueError,'exit'):
                api.analyze_run(root,allow_smoke=True)
        with tempfile.TemporaryDirectory() as temp:
            root=self.write_fixture(Path(temp)/'run')
            path=root/'artifact-manifest.json';m=json.loads(path.read_text())
            m['sha256']['../outside']='digest';path.write_text(json.dumps(m),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'relative'):
                api.analyze_run(root,allow_smoke=True)

    def test_outputs_preserve_full_precision_and_refuse_overwrite(self):
        api=self.api()
        rows,plan=self.rows();bundle=api.aggregate_scores(rows,plan)
        bundle.update(evaluation_scenes=rows,trajectory_diagnostics=[],summary={"eligible_for_report":False,"acs":.1234567890123456})
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'new';api.write_outputs(bundle,output)
            self.assertEqual(json.loads((output/'summary.json').read_text())['acs'],.1234567890123456)
            self.assertIn('initialization_seed',(output/'group_scores.csv').read_text())
            self.assertEqual(len(list(output.glob('*.csv'))),5)
            with self.assertRaises(FileExistsError):api.write_outputs(bundle,output)

    def test_plots_refuse_smoke_by_default_and_hash_the_actual_figures(self):
        self.assertIsNotNone(importlib.util.find_spec('figures.gen_fig_task2_supplement'),
                             'Supplementary figures are not implemented')
        plot=importlib.import_module('figures.gen_fig_task2_supplement')
        api=self.api()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=self.write_fixture(root/'run')
            api.write_outputs(api.analyze_run(run,allow_smoke=True),root/'summary')
            with self.assertRaisesRegex(ValueError,'smoke'):
                plot.plot_bundle(root/'summary',root/'refused')
            self.assertFalse((root/'refused').exists())
            plot.plot_bundle(root/'summary',root/'figures',allow_smoke=True)
            provenance=json.loads((root/'figures/figure_provenance.json').read_text())
            self.assertFalse(provenance['eligible_for_report'])
            self.assertEqual(len(list((root/'figures').glob('*.png'))),2)
            for name,digest in provenance['figure_sha256'].items():
                self.assertEqual(self.hash(root/'figures'/name),digest)
            with self.assertRaises(FileExistsError):
                plot.plot_bundle(root/'summary',root/'figures',allow_smoke=True)


if __name__=='__main__':
    unittest.main()
