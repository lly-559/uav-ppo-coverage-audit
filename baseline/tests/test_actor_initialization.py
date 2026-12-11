"""Random output-head scaling and complete training/control/evaluation hooks."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

class ActorInitializationSelectionTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('policies.actor_initialization'),'Actor initialization adapter is missing.')
        from policies import actor_initialization
        return actor_initialization

    def test_default_is_legacy_one_and_explicit_small_scale_is_preserved(self):
        a=self.api()
        self.assertEqual(a.selected_actor_init_scale({'model':{}}),1.)
        self.assertEqual(a.selected_actor_init_scale({'model':{'actor_init_scale':.01}}),.01)

    def test_invalid_scale_types_and_ranges_fail(self):
        a=self.api()
        for value in [True,None,'0.01',0.,-1.,1.01,np.nan,np.inf]:
            with self.subTest(value=value),self.assertRaises(ValueError):a.selected_actor_init_scale({'model':{'actor_init_scale':value}})

    def test_checkpoint_metadata_cannot_silently_change_initialization_label(self):
        a=self.api();small={'model':{'actor_init_scale':.01}}
        self.assertEqual(a.check_checkpoint_actor_init_scale({'model':{}},None),1.)
        self.assertEqual(a.check_checkpoint_actor_init_scale(small,copy.deepcopy(small)),.01)
        with self.assertRaisesRegex(ValueError,'initialization'):a.check_checkpoint_actor_init_scale(small,{'model':{}})

    def test_ppo_environment_physics_and_attention_cores_are_unchanged(self):
        self.api();root=Path(__file__).resolve().parents[1]
        m=json.loads((root.parent/'frozen-baselines.json').read_text(encoding='utf-8'))
        for name,digest in m['original_runtime_source_sha256'].items():
            if name.startswith(('agents/','envs/','physics/','extractors/','transformers/')):
                self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest,name)

_LIVE=all(importlib.util.find_spec(name) is not None for name in ['torch','gymnasium','yaml'])
@unittest.skipUnless(_LIVE,'The existing server Torch environment is required.')
class ActorInitializationRuntimeTests(unittest.TestCase):
    def config(self):
        import yaml
        root=Path(__file__).resolve().parents[1]
        c=yaml.safe_load((root/'configs/action_cartesian_attention.yaml').read_text(encoding='utf-8'))
        c['model'].update(emb_dim=8,actor_init_scale=.01)
        c['env'].update(uav_num=2,grid_size=2,max_steps=2)
        return c

    def fresh(self,seed=42):
        import torch
        from agents import PPOAgent
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return PPOAgent(emb_dim=8,extractor_type='attention')

    def test_scaling_changes_only_random_actor_weight_and_bias_without_rng_draws(self):
        import torch
        from policies.actor_initialization import initialize_actor
        agent=self.fresh();before={k:v.clone() for k,v in agent.state_dict().items()};rng=torch.random.get_rng_state().clone()
        initialize_actor(agent,.01)
        for name,value in agent.state_dict().items():
            expected=before[name]*.01 if name.startswith('actor.') else before[name]
            self.assertTrue(torch.equal(value,expected),name)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertFalse(agent.optimizer.state)

    def test_default_is_exact_noop_and_repeated_application_is_rejected(self):
        import torch
        from policies.actor_initialization import initialize_actor
        agent=self.fresh();before={k:v.clone() for k,v in agent.state_dict().items()}
        initialize_actor(agent,1.)
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in agent.state_dict().items()))
        with self.assertRaisesRegex(ValueError,'already'):initialize_actor(agent,.01)

    def test_training_records_scale_and_evaluation_loads_without_rescaling(self):
        import torch
        from unittest.mock import patch
        from policies.actor_initialization import initialize_actor
        from scripts.train import train
        from scripts.evaluate import evaluate
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config=self.config()
            with patch('scripts.train.initialize_actor',wraps=initialize_actor) as apply:
                train(config,episodes=1,steps=2,device='cpu',output_dir=str(root/'train'))
            self.assertEqual(apply.call_count,1);self.assertEqual(apply.call_args.args[1],.01)
            saved=torch.load(root/'train/model.pt',map_location='cpu',weights_only=True)
            self.assertEqual(saved['config']['model']['actor_init_scale'],.01)
            before={k:v.clone() for k,v in saved['state_dict'].items()}
            with patch('policies.actor_initialization.initialize_actor',side_effect=AssertionError('Do not rescale loaded policies')):
                evaluate(saved['config'],str(root/'train/model.pt'),seeds=[10010],output_dir=str(root/'evaluation'))
            after=torch.load(root/'train/model.pt',map_location='cpu',weights_only=True)
            self.assertTrue(all(torch.equal(v,after['state_dict'][k]) for k,v in before.items()))
            wrong=copy.deepcopy(saved['config']);wrong['model']['actor_init_scale']=1.
            with self.assertRaisesRegex(ValueError,'initialization'):
                evaluate(wrong,str(root/'train/model.pt'),seeds=[10010],output_dir=str(root/'wrong'))
            self.assertFalse((root/'wrong').exists())

    def test_untrained_control_uses_same_scaling_and_never_runs_ppo_update(self):
        import torch
        from unittest.mock import patch
        from policies.actor_initialization import initialize_actor
        from scripts.run_task2_supplement import run_worker
        config=self.config();expected=self.fresh(seed=342);initialize_actor(expected,.01)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);jobdir=root/'job';jobdir.mkdir()
            job=dict(id='unit-small-head-control',kind='untrained',group='cartesian_small_head',
                     config=config,training_seed=None,initialization_seed=342,policy_seed=20012,
                     action_mode='sampled',checkpoint=None,checkpoint_sha256=None,scene_seeds=[10010],
                     device='cpu',training_steps_added=0,job_dir=str(jobdir),output_dir=str(jobdir/'evaluation'))
            with patch('agents.PPOAgent.update',side_effect=AssertionError('Controls cannot train')):
                run_worker(job)
            saved=torch.load(jobdir/'initialized.pt',map_location='cpu',weights_only=True)
            self.assertTrue(all(torch.equal(value,saved['state_dict'][name]) for name,value in expected.state_dict().items()))
            payload=json.loads((jobdir/'evaluation/evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(payload['policy']['training_steps'],0)
            self.assertEqual(payload['actor_init_scale'],.01)

if __name__=='__main__':unittest.main()
