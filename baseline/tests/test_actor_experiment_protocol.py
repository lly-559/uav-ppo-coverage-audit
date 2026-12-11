"""Budget, frozen-baseline reuse, controls and held-out seed contracts."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import yaml

class ActorProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parents[1]
        self.manifest=json.loads((self.root.parent/'frozen-baselines.json').read_text(encoding='utf-8'))
        self.small=yaml.safe_load((self.root/'configs/actor_small_cartesian.yaml').read_text(encoding='utf-8'))
        self.greedy=yaml.safe_load((self.root/'configs/physical_greedy.yaml').read_text(encoding='utf-8'))
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.output=Path(self.temp.name)/'new-run'

    def build(self,**kwargs):
        self.assertIsNotNone(importlib.util.find_spec('scripts.run_actor_init_experiment'),'Actor experiment runner is missing.')
        from scripts.run_actor_init_experiment import build_actor_protocol
        return build_actor_protocol(self.manifest,self.small,self.greedy,self.output,**kwargs)

    def test_formal_reuses_six_models_and_trains_only_three_new_models(self):
        p=self.build()
        self.assertEqual(len(p['new_training_jobs']),3);self.assertEqual(len(p['reused_models']),6)
        self.assertEqual(p['planned_new_training_environment_steps'],76800)
        self.assertEqual(len(p['evaluation_jobs']),67);self.assertEqual(p['evaluation_scene_episodes'],1340)
        self.assertEqual({j['training_seed'] for j in p['new_training_jobs']},{42,142,242})
        self.assertTrue(all(j['group']=='cartesian_small_head' for j in p['new_training_jobs']))
        self.assertFalse(self.output.exists())

    def test_all_untrained_and_physical_controls_are_preserved(self):
        p=self.build();kinds=[j['kind'] for j in p['evaluation_jobs']]
        self.assertEqual([kinds.count(k) for k in ['trained','untrained','uniform_random','greedy']],[36,27,3,1])
        for group in ['polar','cartesian','cartesian_small_head']:
            init={j['initialization_seed'] for j in p['evaluation_jobs'] if j['kind']=='untrained' and j['group']==group}
            self.assertEqual(init,{342,442,542})

    def test_new_final_scenes_and_policy_repeats_do_not_reuse_prior_evaluations(self):
        p=self.build();self.assertEqual(p['scene_seeds'],list(range(10050,10070)))
        self.assertEqual(p['policy_seeds'],[20009,20010,20011])
        self.assertFalse(set(p['scene_seeds']) & set(range(10000,10050)))

    def test_only_initialization_differs_between_cartesian_conditions(self):
        p=self.build();jobs=p['evaluation_jobs']
        old=copy.deepcopy(next(j['config'] for j in jobs if j['group']=='cartesian'))
        new=copy.deepcopy(next(j['config'] for j in jobs if j['group']=='cartesian_small_head'))
        self.assertEqual(new['model']['actor_init_scale'],.01)
        for c in [old,new]:c.pop('seed');c['train'].pop('checkpoint');c['model'].pop('actor_init_scale',None)
        self.assertEqual(old,new)

    def test_smoke_is_one_new_eight_step_training_and_eleven_short_evaluations(self):
        p=self.build(smoke=True)
        self.assertEqual(len(p['new_training_jobs']),1);self.assertEqual(len(p['reused_models']),2)
        self.assertEqual(p['planned_new_training_environment_steps'],8)
        self.assertEqual(len(p['evaluation_jobs']),11);self.assertEqual(p['evaluation_scene_episodes'],11)
        self.assertTrue(all(j['config']['env']['max_steps']==8 for j in p['evaluation_jobs']))
        self.assertFalse(p['eligible_for_report']);self.assertEqual(p['scene_seeds'],[10010])

    def test_changed_physics_ppo_or_budget_is_rejected_before_output(self):
        for section,key,value in [('env','cover_range',123.),('agent','learning_rate',.01),('train','episodes',200)]:
            old=copy.deepcopy(self.small);self.small[section][key]=value
            with self.subTest(section=section),self.assertRaises(ValueError):self.build()
            self.small=old
        self.assertFalse(self.output.exists())

    def test_missing_or_duplicate_baseline_and_wrong_scale_are_rejected(self):
        for kind in ['missing','duplicate','scale','windows_path']:
            m=copy.deepcopy(self.manifest);c=copy.deepcopy(self.small)
            if kind=='missing':self.manifest['baseline_models'].pop()
            elif kind=='duplicate':self.manifest['baseline_models'][-1]=self.manifest['baseline_models'][0]
            elif kind=='scale':self.small['model']['actor_init_scale']=.1
            else:self.manifest['baseline_models'][0]['training_json']=self.manifest['baseline_models'][0]['training_json'].replace('/','\\')
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.build()
            self.manifest=m;self.small=c

    def test_existing_output_cannot_be_overwritten(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):self.build()

    def test_plan_only_cli_does_not_write_results(self):
        self.build()
        result=subprocess.run([sys.executable,'-B','-m','scripts.run_actor_init_experiment','--manifest',str(self.root.parent/'frozen-baselines.json'),
                               '--output-dir',str(self.output),'--plan-only'],cwd=self.root,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['planned_new_training_environment_steps'],76800)
        self.assertFalse(self.output.exists())

if __name__=='__main__':unittest.main()
