"""Integration checks for communication success and per-phase battery costs.

The small configuration uses analytic test values, not paper experiment
defaults. A partial flight stops when its energy is exhausted; a partial
hover phase receives no full-slot coverage credit. These are explicit
engineering choices for a simulator with discrete coverage time slots.
"""

import unittest

import numpy as np

from envs.uav_coverage_env import MultiUAVCoverageEnv, make_env


def physics_fixture():
    return {
        "channel": {
            "height_m": 100.0,
            "carrier_frequency_hz": 1e9,
            "d0_m": 50.0,
            "p1_m": 200.0,
            "transmit_power_w": 1.0,
            "noise_power_w": 1e-8,
            "bandwidth_hz": 1e6,
            "packet_bits": 1000.0,
            "delay_threshold_seconds": 0.1,
        },
        "energy": {
            "hover_seconds": 3.0,
            "control_power_w": 1.5,
            "rotor": {
                "profile_power_w": 2.0,
                "induced_power_w": 3.0,
                "tip_speed_m_s": 2.0,
                "induced_velocity_m_s": 1.0,
                "drag_ratio": 1.0,
                "air_density_kg_m3": 1.0,
                "rotor_solidity": 1.0,
                "disc_area_m2": 2.0,
            },
        },
    }


def small_environment(*, legacy=False, **overrides):
    configuration = {
        "uav_num": 2, "grid_size": 2, "map_size": 100.0,
        "max_steps": 4, "max_speed": 2.0, "flight_seconds": 2.0,
        "cover_range": 5.0, "comm_range": 80.0, "battery_joules": 1000.0,
    }
    if not legacy:
        configuration["physics_config"] = physics_fixture()
    configuration.update(overrides)
    return make_env(configuration)


def place_on_distinct_pois(env):
    env.reset(seed=7)
    env.uav_pos = np.array([env.poi_pos[0], env.poi_pos[-1]], dtype=np.float32)


def hover_step(env):
    return env.step(np.zeros((env.uav_num, 2), dtype=np.float32))


class PhysicalEnvironmentTests(unittest.TestCase):
    def test_successful_links_update_coverage_metrics_and_poi_observation(self):
        env = small_environment()
        place_on_distinct_pois(env)
        obs, reward, terminated, truncated, info = hover_step(env)
        expected = [[True, False, False, False], [False, False, False, True]]
        np.testing.assert_array_equal(info["physical_coverage"], expected)
        np.testing.assert_array_equal(info["communication_success"], expected)
        np.testing.assert_array_equal(env.cover_count, [1, 0, 0, 1])
        np.testing.assert_array_equal(obs[1][:, 2], [1, 0, 0, 1])
        np.testing.assert_array_equal(obs[1][:, 3], [0.5, 0, 0, 0.5])
        self.assertEqual(info["acs"], 0.5)
        self.assertEqual(info["fairness"], 0.5)
        np.testing.assert_allclose(reward, [0.25, 0.25])
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_geometry_does_not_count_as_coverage_when_delay_fails(self):
        physics = physics_fixture()
        physics["channel"]["packet_bits"] = 1e12
        env = small_environment(physics_config=physics)
        place_on_distinct_pois(env)
        _, _, _, _, info = hover_step(env)
        self.assertEqual(int(info["physical_coverage"].sum()), 2)
        self.assertFalse(info["communication_success"].any())
        np.testing.assert_array_equal(env.cover_count, [0, 0, 0, 0])
        self.assertEqual(info["acs"], 0.0)
        self.assertEqual(info["fairness"], 0.0)
        # Failed transmissions still consume radio energy.
        np.testing.assert_allclose(info["energy_step_j"], [40.5, 40.5])

    def test_increasing_distance_reduces_rate_inside_geometric_range(self):
        env = small_environment(cover_range=60.0)
        place_on_distinct_pois(env)
        env.energy[1] = 0.0
        close = hover_step(env)[-1]["link_rate_bps"][0, 0]
        place_on_distinct_pois(env)
        env.energy[1] = 0.0
        env.uav_pos[0] += [40.0, 0.0]
        info = hover_step(env)[-1]
        self.assertTrue(info["physical_coverage"][0, 0])
        self.assertGreater(info["link_rate_bps"][0, 0], 0)
        self.assertLess(info["link_rate_bps"][0, 0], close)

    def test_overlapping_active_uav_reduces_rate_by_interference(self):
        env = small_environment()
        place_on_distinct_pois(env)
        alone = hover_step(env)[-1]["link_rate_bps"][0, 0]
        place_on_distinct_pois(env)
        env.uav_pos[1] = env.poi_pos[0]
        info = hover_step(env)[-1]
        self.assertLess(info["link_rate_bps"][0, 0], alone)
        self.assertEqual(int(info["physical_coverage"][:, 0].sum()), 2)

    def test_spent_energy_matches_all_four_phase_terms(self):
        env = small_environment()
        place_on_distinct_pois(env)
        info = hover_step(env)[-1]
        # PF(0)=5 W, one PoI and one neighbor per UAV, PT=1 W, PC=1.5 W.
        np.testing.assert_allclose(info["flight_energy_j"], [10.0, 10.0])
        np.testing.assert_allclose(info["hover_service_energy_j"], [18.0, 18.0])
        np.testing.assert_allclose(info["neighbor_energy_j"], [5.0, 5.0])
        np.testing.assert_allclose(info["control_energy_j"], [7.5, 7.5])
        np.testing.assert_allclose(info["energy_step_j"], [40.5, 40.5])
        np.testing.assert_allclose(env.energy, [959.5, 959.5])

    def test_dead_uav_neither_moves_transmits_nor_spends_energy(self):
        env = small_environment()
        place_on_distinct_pois(env)
        env.energy[0] = 0.0
        before = env.uav_pos[0].copy()
        _, _, _, _, info = env.step(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32))
        np.testing.assert_array_equal(env.uav_pos[0], before)
        self.assertFalse(info["communication_success"][0].any())
        self.assertEqual(info["energy_step_j"][0], 0.0)
        self.assertEqual(env.energy[0], 0.0)

    def test_partial_flight_stops_at_available_energy_and_cannot_serve(self):
        env = small_environment()
        place_on_distinct_pois(env)
        env.energy[0] = 7.5
        _, _, _, _, info = env.step(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32))
        # Hand-derived flying-phase power: 17.457604815269937 + 1 + 1.5 W.
        expected_x = 25.0 + 15.0 / 19.957604815269937
        np.testing.assert_allclose(env.uav_pos[0], [expected_x, 25.0], atol=2e-6)
        self.assertAlmostEqual(info["energy_step_j"][0], 7.5)
        self.assertEqual(env.energy[0], 0.0)
        self.assertFalse(info["communication_success"][0].any())

    def test_partial_hover_spends_remaining_energy_without_full_slot_credit(self):
        env = small_environment()
        place_on_distinct_pois(env)
        env.energy[0] = 30.0  # Full slot requires 40.5 J.
        _, _, terminated, _, info = hover_step(env)
        self.assertAlmostEqual(info["energy_step_j"][0], 30.0)
        self.assertEqual(env.energy[0], 0.0)
        self.assertTrue(info["physical_coverage"][0, 0])
        self.assertFalse(info["communication_success"][0].any())
        np.testing.assert_array_equal(env.cover_count, [0, 0, 0, 1])
        self.assertFalse(terminated)

    def test_exact_full_slot_energy_allows_service_then_terminates(self):
        env = small_environment()
        place_on_distinct_pois(env)
        env.energy.fill(40.5)
        _, _, terminated, truncated, info = hover_step(env)
        np.testing.assert_array_equal(env.energy, [0.0, 0.0])
        np.testing.assert_array_equal(env.cover_count, [1, 0, 0, 1])
        np.testing.assert_allclose(info["energy_step_j"], [40.5, 40.5])
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_all_dead_uavs_terminate_without_motion_or_coverage(self):
        env = small_environment()
        place_on_distinct_pois(env)
        env.energy.fill(0.0)
        before = env.uav_pos.copy()
        _, _, terminated, _, info = env.step(np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float32))
        np.testing.assert_array_equal(env.uav_pos, before)
        np.testing.assert_array_equal(info["energy_step_j"], [0.0, 0.0])
        self.assertFalse(info["communication_success"].any())
        self.assertTrue(terminated)

    def test_hover_phase_must_allow_time_to_finish_the_packet(self):
        physics = physics_fixture()
        physics["energy"]["hover_seconds"] = 1e-7
        env = small_environment(physics_config=physics)
        place_on_distinct_pois(env)
        info = hover_step(env)[-1]
        self.assertTrue(info["physical_coverage"].any())
        self.assertFalse(info["communication_success"].any())

    def test_observation_contract_survives_entity_count_changes(self):
        for uavs, grid in ((2, 2), (4, 3)):
            with self.subTest(uavs=uavs, grid=grid):
                env = small_environment(uav_num=uavs, grid_size=grid)
                env.reset(seed=7)
                obs, reward, _, _, info = hover_step(env)
                self.assertEqual(obs[0].shape, (uavs, 4))
                self.assertEqual(obs[1].shape, (grid * grid, 4))
                self.assertEqual(obs[2].shape, (uavs, uavs - 1, 5))
                self.assertEqual(reward.shape, (uavs,))
                self.assertEqual(info["communication_success"].shape, (uavs, grid * grid))
                for value in obs:
                    self.assertTrue(np.isfinite(value).all())

    def test_reset_clears_service_and_energy_diagnostics(self):
        env = small_environment()
        place_on_distinct_pois(env)
        hover_step(env)
        _, info = env.reset(seed=7)
        np.testing.assert_array_equal(env.cover_count, [0, 0, 0, 0])
        np.testing.assert_array_equal(info["energy_step_j"], [0.0, 0.0])
        self.assertFalse(info["communication_success"].any())

    def test_absent_physics_config_preserves_original_geometric_baseline(self):
        env = small_environment(legacy=True)
        place_on_distinct_pois(env)
        info = hover_step(env)[-1]
        np.testing.assert_array_equal(env.cover_count, [1, 0, 0, 1])
        np.testing.assert_allclose(env.energy, [640.0, 640.0])
        self.assertEqual(info["acs"], 0.5)

    def test_invalid_physics_units_are_rejected_at_construction(self):
        for section, name, value in (
            ("channel", "noise_power_w", 0.0),
            ("energy", "hover_seconds", 0.0),
            ("energy", "control_power_w", -1.0),
        ):
            with self.subTest(section=section, name=name), self.assertRaises(ValueError):
                physics = physics_fixture()
                physics[section][name] = value
                small_environment(physics_config=physics)

    def test_nonfinite_physical_actions_are_rejected_before_motion(self):
        env = small_environment()
        place_on_distinct_pois(env)
        before = env.uav_pos.copy()
        with self.assertRaises(ValueError):
            env.step(np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32))
        np.testing.assert_array_equal(env.uav_pos, before)


if __name__ == "__main__":
    unittest.main()
