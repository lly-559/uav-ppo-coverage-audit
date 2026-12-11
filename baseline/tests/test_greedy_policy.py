"""Hand-check the least-covered, then nearest PoI rule without Torch or Gym."""

import copy
import math
import unittest

import numpy as np


class GreedyPolicyTests(unittest.TestCase):
    def actions(self, own, poi, neighbors=None, **overrides):
        try:
            from policies.greedy import greedy_actions
        except ModuleNotFoundError as exc:
            if exc.name in ("policies", "policies.greedy"):
                self.fail("The greedy rule policy has not been implemented.")
            raise
        if neighbors is None:
            neighbors = np.zeros((len(own), max(len(own) - 1, 0), 5), dtype=np.float32)
        parameters = {"map_size": 100.0, "max_speed": 25.0, "flight_seconds": 2.0}
        parameters.update(overrides)
        return greedy_actions((own, poi, neighbors), **parameters)

    def test_lower_coverage_has_priority_over_shorter_distance(self):
        own = np.array([[1, 0.5, 0.5, 0]], dtype=np.float32)
        poi = np.array([[0.6, 0.5, 0.8, 0], [0.5, 0.9, 0, 0]], dtype=np.float32)
        # The under-covered northern PoI is 40 m away; the eastern one is 10 m.
        np.testing.assert_allclose(self.actions(own, poi), [[20, math.pi / 2]], rtol=1e-6)

    def test_equal_coverage_chooses_the_nearest_poi(self):
        own = np.array([[1, 0.5, 0.5, 0]], dtype=np.float32)
        poi = np.array([[0.8, 0.5, 0, 0], [0.5, 0.6, 0, 0]], dtype=np.float32)
        np.testing.assert_allclose(self.actions(own, poi), [[5, math.pi / 2]], rtol=1e-6)

    def test_speed_and_heading_reach_a_three_four_five_target_without_overshoot(self):
        own = np.array([[1, 0.5, 0.5, 0]], dtype=np.float32)
        poi = np.array([[0.53, 0.54, 0, 0]], dtype=np.float32)
        action = self.actions(own, poi)
        # Displacement (3,4) metres has length 5; flight lasts 2 seconds.
        np.testing.assert_allclose(action, [[2.5, 0.927295218]], rtol=1e-6, atol=1e-6)
        self.assertEqual(action.dtype, np.float32)
        end = np.array([50, 50]) + 2 * action[0, 0] * np.array([
            np.cos(action[0, 1]), np.sin(action[0, 1]),
        ])
        np.testing.assert_allclose(end, [53, 54], atol=1e-5)

    def test_speed_cap_and_heading_cover_all_four_directions(self):
        own = np.tile([1, 0.5, 0.5, 0], (4, 1)).astype(np.float32)
        poi = np.array([
            [[1, 0.5, 0, 0]], [[0.5, 1, 0, 0]],
            [[0, 0.5, 0, 0]], [[0.5, 0, 0, 0]],
        ], dtype=np.float32)
        expected = [[10, 0], [10, math.pi / 2], [10, math.pi], [10, -math.pi / 2]]
        np.testing.assert_allclose(self.actions(own, poi, max_speed=10), expected, atol=1e-6)

    def test_at_target_or_depleted_energy_outputs_zero_speed_and_heading(self):
        own = np.array([[1, 0.5, 0.5, 0], [0, 0.1, 0.1, 0]], dtype=np.float32)
        poi = np.array([[0.5, 0.5, 0, 0]], dtype=np.float32)
        np.testing.assert_array_equal(self.actions(own, poi), [[0, 0], [0, 0]])

    def test_tied_candidates_use_coordinates_not_poi_order(self):
        own = np.array([[1, 0.5, 0.5, 0]], dtype=np.float32)
        poi = np.array([
            [0.75, 0.5, 0, 0], [0.5, 0.75, 0, 0], [0.25, 0.5, 0, 0],
        ], dtype=np.float32)
        expected = [[12.5, math.pi]]
        for permutation in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            np.testing.assert_allclose(self.actions(own, poi[permutation]), expected, atol=1e-6)

    def test_shared_and_per_uav_poi_inputs_give_the_same_actions(self):
        own = np.array([[1, 0.25, 0.5, 0], [1, 0.5, 0.25, 0]], dtype=np.float32)
        poi = np.array([[0.5, 0.5, 0, 0]], dtype=np.float32)
        shared = self.actions(own, poi)
        repeated = self.actions(own, np.repeat(poi[None], 2, axis=0))
        np.testing.assert_array_equal(shared, repeated)
        np.testing.assert_allclose(shared, [[12.5, 0], [12.5, math.pi / 2]], atol=1e-6)
        np.testing.assert_array_equal(self.actions(own[::-1], poi), shared[::-1])

    def test_neighbor_information_is_ignored_and_observations_are_not_modified(self):
        own = np.array([[1, 0.25, 0.5, 0], [1, 0.5, 0.25, 0]], dtype=np.float32)
        poi = np.array([[0.5, 0.5, 0, 0]], dtype=np.float32)
        neighbors = np.ones((2, 1, 5), dtype=np.float32)
        original = copy.deepcopy((own, poi, neighbors))
        first = self.actions(own, poi, neighbors)
        second = self.actions(own, poi, np.full_like(neighbors, -100))
        np.testing.assert_array_equal(first, second)
        for actual, expected in zip((own, poi, neighbors), original):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_shapes_geometry_and_units_are_rejected(self):
        own = np.array([[1, 0.5, 0.5, 0]], dtype=np.float32)
        poi = np.array([[0.75, 0.5, 0, 0]], dtype=np.float32)
        malformed = (
            (own[:, :3], poi), (own, poi[:, :3]), (own, np.empty((0, 4))),
            (own, np.repeat(poi[None], 2, axis=0)), (np.full_like(own, np.nan), poi),
            (own, np.full_like(poi, np.inf)),
        )
        for bad_own, bad_poi in malformed:
            with self.subTest(own_shape=bad_own.shape, poi_shape=bad_poi.shape), self.assertRaises(ValueError):
                self.actions(bad_own, bad_poi)
        for name in ("map_size", "max_speed", "flight_seconds"):
            for value in (0, -1, float("nan"), float("inf")):
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    self.actions(own, poi, **{name: value})


if __name__ == "__main__":
    unittest.main()
