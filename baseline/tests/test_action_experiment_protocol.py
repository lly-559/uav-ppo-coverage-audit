"""Verify the single-variable, paired-seed experiment before running training."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import yaml

class ActionProtocolTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[1]/'configs'
        self.polar=yaml.safe_load((root/'action_polar_attention.yaml').read_text(encoding='utf-8'))
        self.cart=yaml.safe_load((root/'action_cartesian_attention.yaml').read_text(encoding='utf-8'))
        self.greedy=yaml.safe_load((root/'physical_greedy.yaml').read_text(encoding='utf-8'))
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.output=Path(self.temp.name)/'new-result'

    def build(self,**kw):
        self.assertIsNotNone(importlib.util.find_spec('scripts.run_action_experiment'),
                             'The paired experiment orchestrator is not implemented.')
        from scripts.run_action_experiment import build_protocol
        return build_protocol(self.polar,self.cart,self.greedy,self.output,**kw)

    def test_formal_protocol_has_six_training_runs_and_all_controls(self):
        plan=self.build()
        self.assertEqual(len(plan['training_jobs']),6)
        self.assertEqual(len(plan['evaluation_jobs']),46)
        self.assertEqual(plan['evaluation_scene_episodes'],920)
        self.assertEqual(plan['planned_training_environment_steps'],153600)
        self.assertEqual({(j['variant'],j['training_seed']) for j in plan['training_jobs']},
                         {(v,s) for v in ('polar','cartesian') for s in (42,142,242)})
        self.assertFalse(self.output.exists())
        kinds=[j['kind'] for j in plan['evaluation_jobs']]
        self.assertEqual([kinds.count(k) for k in ('trained','untrained','uniform_random','greedy')],[24,18,3,1])

    def test_final_scenes_and_policy_seeds_are_unused_by_first_experiment(self):
        plan=self.build()
        self.assertEqual(plan['scene_seeds'],list(range(10030,10050)))
        self.assertEqual(plan['policy_seeds'],[20006,20007,20008])
        self.assertFalse(set(plan['scene_seeds']) & set(range(10000,10030)))
        self.assertFalse(set(plan['scene_seeds']) & set(range(42,342)))
        self.assertEqual(plan['initialization_seeds'],[342,442,542])

    def test_smoke_is_small_and_ineligible(self):
        plan=self.build(smoke=True)
        self.assertEqual(len(plan['training_jobs']),2)
        self.assertEqual(len(plan['evaluation_jobs']),8)
        self.assertEqual(plan['evaluation_scene_episodes'],8)
        self.assertEqual(plan['planned_training_environment_steps'],16)
        self.assertFalse(plan['eligible_for_report'])
        self.assertTrue(all(j['config']['env']['max_steps']==8 for j in plan['training_jobs']))
        self.assertTrue(all(j['config']['train']['episodes']==1 for j in plan['training_jobs']))

    def test_input_configs_are_not_mutated_and_raw_ppo_stays_matched(self):
        old=json.dumps([self.polar,self.cart,self.greedy],sort_keys=True)
        plan=self.build()
        self.assertEqual(old,json.dumps([self.polar,self.cart,self.greedy],sort_keys=True))
        a=copy.deepcopy(plan['training_jobs'][0]['config'])
        b=copy.deepcopy(next(j['config'] for j in plan['training_jobs'] if j['variant']=='cartesian'))
        for c in (a,b):
            c['model'].pop('action_parameterization')
            c['train'].pop('checkpoint')
        self.assertEqual(a,b)

    def test_environment_or_ppo_changes_are_rejected_before_writing(self):
        for section,key,value in [('env','cover_range',100.),('agent','learning_rate',.001)]:
            with self.subTest(section=section):
                old=copy.deepcopy(self.cart)
                self.cart[section][key]=value
                with self.assertRaisesRegex(ValueError,'matched'):self.build()
                self.cart=old
        self.assertFalse(self.output.exists())

    def test_wrong_budget_or_architecture_cannot_silently_enter_protocol(self):
        for section,key,value in [('train','episodes',200),('env','max_steps',512),
                                  ('model','extractor','mean'),('model','use_neighbors',False)]:
            old=copy.deepcopy(self.polar)
            self.polar[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.build()
            self.polar=old

    def test_existing_output_is_not_reused(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):self.build()

    def test_parameterization_labels_must_be_explicit_and_correct(self):
        self.cart['model']['action_parameterization']='polar'
        with self.assertRaisesRegex(ValueError,'parameterization'):self.build()

    def test_training_file_preserves_numeric_units_under_yaml_loader(self):
        self.build()
        import scripts.run_action_experiment as runner
        self.assertTrue(hasattr(runner,'training_config_text'),'Typed training config serialization is missing.')
        text=runner.training_config_text(self.polar)
        restored=yaml.safe_load(text)
        self.assertEqual(restored,self.polar)
        self.assertIsInstance(restored['env']['physics_config']['channel']['noise_power_w'],float)

if __name__=='__main__':unittest.main()
