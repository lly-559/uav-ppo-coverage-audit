"""Coordinate conversion and live PPO integration for the private experiment."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

class ActionMappingTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('policies.action_mapping'),
                             'The action-coordinate adapter is not implemented.')
        from policies.action_mapping import physical_actions
        return physical_actions

    def test_polar_mode_is_bitwise_compatible_with_previous_formula(self):
        import math
        a=np.random.default_rng(8).uniform(-1,1,(100,2)).astype(np.float32)
        old=np.stack(((a[:,0]+1)*.5*25.,a[:,1]*math.pi),axis=-1).astype(np.float32)
        np.testing.assert_array_equal(self.api()(a,25.,'polar'),old)

    def test_cartesian_axis_directions_and_origin(self):
        a=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1]],dtype=np.float32)
        p=self.api()(a,25.,'cartesian')
        np.testing.assert_allclose(p[:,0],[0,25,25,25,25])
        np.testing.assert_allclose(p[:,1],[0,0,np.pi/2,np.pi,-np.pi/2],atol=1e-6)
        self.assertEqual(p.dtype,np.float32)

    def test_cartesian_length_and_radial_speed_cap(self):
        p=self.api()([[.3,.4],[1,1],[-1,-1]],25.,'cartesian')
        np.testing.assert_allclose(p[:,0],[12.5,25,25])
        np.testing.assert_allclose(p[:,1],[np.arctan2(.4,.3),np.pi/4,-3*np.pi/4],atol=1e-6)

    def test_cartesian_ninety_degree_rotation_rotates_physical_velocity(self):
        a=np.random.default_rng(42).uniform(-1,1,(60,2)).astype(np.float32)
        rotated=np.stack((-a[:,1],a[:,0]),axis=-1)
        def v(raw):
            p=self.api()(raw,25.,'cartesian')
            return np.stack((p[:,0]*np.cos(p[:,1]),p[:,0]*np.sin(p[:,1])),axis=-1)
        expected=v(a)
        np.testing.assert_allclose(v(rotated),np.stack((-expected[:,1],expected[:,0]),axis=-1),atol=5e-6)

    def test_cartesian_symmetric_commands_have_no_preferred_direction(self):
        a=np.array([[.3,.4],[-.3,.4],[-.3,-.4],[.3,-.4]],dtype=np.float32)
        p=self.api()(a,25.,'cartesian')
        self.assertAlmostEqual(float(np.mean(p[:,0]*np.cos(p[:,1]))),0.,places=5)
        self.assertAlmostEqual(float(np.mean(p[:,0]*np.sin(p[:,1]))),0.,places=5)

    def test_mapping_preserves_input_and_batch_permutation(self):
        a=np.array([[.2,-.3],[1.,.1],[-.4,.5]],dtype=np.float32)
        old=a.copy()
        p=self.api()(a,25.,'cartesian')
        np.testing.assert_array_equal(a,old)
        np.testing.assert_array_equal(self.api()(a[[2,0,1]],25.,'cartesian'),p[[2,0,1]])
        self.assertEqual(self.api()(np.zeros((0,2)),25.,'cartesian').shape,(0,2))

    def test_invalid_shapes_ranges_units_and_selector_fail(self):
        for a,speed,mode in [([0,0],25.,'cartesian'),([[2,0]],25.,'cartesian'),
                             ([[np.nan,0]],25.,'polar'),([[0,0]],0.,'cartesian'),
                             ([[0,0]],np.inf,'polar'),([[0,0]],25.,'unknown')]:
            with self.subTest(a=a,speed=speed,mode=mode),self.assertRaises(ValueError):
                self.api()(a,speed,mode)

    def test_selector_defaults_to_legacy_polar_and_checks_checkpoint(self):
        self.api()
        from policies.action_mapping import selected_parameterization,check_checkpoint_parameterization
        self.assertEqual(selected_parameterization({'model':{}}),'polar')
        cart={'model':{'action_parameterization':'cartesian'}}
        self.assertEqual(check_checkpoint_parameterization(cart,copy.deepcopy(cart)),'cartesian')
        self.assertEqual(check_checkpoint_parameterization({'model':{}},None),'polar')
        with self.assertRaisesRegex(ValueError,'parameterization'):
            check_checkpoint_parameterization(cart,{'model':{}})
        with self.assertRaisesRegex(ValueError,'parameterization'):
            selected_parameterization({'model':{'action_parameterization':'unknown'}})

_RUNTIME=all(importlib.util.find_spec(name) is not None for name in ('torch','numpy','gymnasium','yaml'))
@unittest.skipUnless(_RUNTIME,'Live training/evaluation integration requires the existing server environment.')
class ActionMappingRuntimeTests(unittest.TestCase):
    def setUp(self):
        import yaml
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        repo=Path(__file__).resolve().parents[1]
        self.config=yaml.safe_load((repo/'configs/physical_attention.yaml').read_text(encoding='utf-8'))
        self.config['env'].update(uav_num=2,grid_size=2,max_steps=3)
        self.config['model'].update(emb_dim=8,action_parameterization='cartesian')

    def test_training_and_evaluation_use_cartesian_mapping_and_keep_config(self):
        import torch
        from unittest.mock import patch
        from policies.action_mapping import physical_actions
        from scripts.train import train
        from scripts.evaluate import evaluate
        with patch('scripts.train.physical_actions',wraps=physical_actions) as mapping:
            train(self.config,episodes=1,steps=3,device='cpu',output_dir=str(self.root/'train'))
        self.assertEqual(mapping.call_count,3)
        self.assertTrue(all(call.kwargs.get('parameterization')=='cartesian' for call in mapping.call_args_list))
        saved=torch.load(self.root/'train/model.pt',weights_only=True,map_location='cpu')
        self.assertEqual(saved['config']['model']['action_parameterization'],'cartesian')
        evaluate(saved['config'],str(self.root/'train/model.pt'),seeds=[10030],device='cpu',
                 output_dir=str(self.root/'evaluation'),action_mode='sampled',policy_seed=20006)
        with np.load(self.root/'evaluation/trajectory_seed_10030.npz',allow_pickle=False) as z:
            for raw,actual in zip(z['normalized_actions'],z['actions_m_s_rad']):
                np.testing.assert_array_equal(physical_actions(raw,25.,'cartesian'),actual)

    def test_checkpoint_cannot_be_silently_evaluated_in_other_coordinates(self):
        import torch
        from agents import PPOAgent
        from scripts.evaluate import evaluate
        model=PPOAgent(emb_dim=8,extractor_type='attention')
        checkpoint=self.root/'cartesian.pt'
        torch.save({'state_dict':model.state_dict(),'config':self.config},checkpoint)
        wrong=copy.deepcopy(self.config);wrong['model']['action_parameterization']='polar'
        with self.assertRaisesRegex(ValueError,'parameterization'):
            evaluate(wrong,str(checkpoint),seeds=[10030],output_dir=str(self.root/'bad'))
        self.assertFalse((self.root/'bad').exists())

if __name__=='__main__':unittest.main()
