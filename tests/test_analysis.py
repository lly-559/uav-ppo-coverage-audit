"""Scientific regression tests: averaging levels, pairing and action semantics."""
import math
import unittest
import numpy as np
from src.analysis import aggregate, paired_deltas, physical_velocity, gaussian_heading_moment


class AnalysisTests(unittest.TestCase):
    def test_scene_repeats_are_not_independent_models(self):
        # Pooling four scenes would give 0.75; equally weighted models give 0.5.
        rows = [dict(kind='trained', group='g', action_mode='sampled', training_seed='42',
                     policy_seed='1', scene_seed=str(i), acs='1', fairness='1') for i in range(3)]
        rows += [dict(kind='trained', group='g', action_mode='sampled', training_seed='142',
                      policy_seed='1', scene_seed='0', acs='0', fairness='0')]
        out = aggregate(rows)[0]
        self.assertAlmostEqual(out['acs_mean'], 0.5)
        self.assertAlmostEqual(out['acs_std'], math.sqrt(0.5))
        self.assertEqual(out['replicate_count'], 2)

    def test_pairing_uses_seed_identity_not_row_position(self):
        a = [{'seed':42,'value':1.}, {'seed':142,'value':3.}]
        b = [{'seed':142,'value':4.}, {'seed':42,'value':6.}]
        self.assertEqual(paired_deltas(a,b), [(42,5.),(142,1.)])

    def test_missing_pair_is_rejected(self):
        with self.assertRaises(ValueError):
            paired_deltas([{'seed':42,'value':1.}], [{'seed':142,'value':2.}])

    def test_cartesian_projection_respects_velocity_norm(self):
        v = physical_velocity(np.array([[1.,1.],[0.,0.],[-1.,0.]]),25.,'cartesian')
        np.testing.assert_allclose(np.linalg.norm(v,axis=1), [25.,0.,25.],atol=1e-10)
        np.testing.assert_allclose(v[2],[-25.,0.],atol=1e-10)

    def test_zero_polar_command_is_half_speed_east(self):
        v = physical_velocity(np.array([[0.,0.]]),25.,'polar')
        np.testing.assert_allclose(v, [[12.5,0.]],atol=1e-10)

    def test_zero_variance_heading_matches_deterministic_angle(self):
        c,s = gaussian_heading_moment(0.,0.)
        self.assertAlmostEqual(c,1.)
        self.assertAlmostEqual(s,0.)

    def test_symmetric_gaussian_has_zero_sine_but_not_uniform_heading(self):
        c,s = gaussian_heading_moment(0.,0.2)
        self.assertAlmostEqual(s,0.,places=12)
        self.assertGreater(c,0.8)

    def test_training_dynamics_summary_matches_archived_counts(self):
        from pathlib import Path
        from src.training_dynamics import summarize_training_dynamics
        root = Path(__file__).resolve().parents[1]
        curves, seeds, groups = summarize_training_dynamics(root)
        self.assertEqual(len(curves), 400)
        self.assertEqual(len(seeds), 12)
        self.assertEqual(len(groups), 4)
        small = next(g for g in groups if g['group'] == 'cartesian_small_head')
        self.assertGreater(small['ep1_acs_mean'], 0.60)
        self.assertLess(small['ep91_100_acs_mean'], 0.25)
        self.assertGreater(small['ep1_value_loss_mean'], 50.0)


if __name__ == '__main__':
    unittest.main()
