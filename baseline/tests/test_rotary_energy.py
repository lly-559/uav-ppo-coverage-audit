"""Analytic checks for equation (14) and all four time-slot energy terms."""

import unittest

import numpy as np

from physics.energy import RotaryWingModel


def toy_model(**overrides):
    parameters = {
        "profile_power_w": 2.0,
        "induced_power_w": 3.0,
        "tip_speed_m_s": 2.0,
        "induced_velocity_m_s": 1.0,
        "drag_ratio": 1.0,
        "air_density_kg_m3": 1.0,
        "rotor_solidity": 1.0,
        "disc_area_m2": 2.0,
    }
    parameters.update(overrides)
    return RotaryWingModel(**parameters)


def energy(model, speed=0.0, **overrides):
    parameters = {
        "poi_links": 2,
        "neighbor_links": 3,
        "flight_seconds": 2.0,
        "hover_seconds": 3.0,
        "transmit_power_w": 0.5,
        "control_power_w": 1.5,
    }
    parameters.update(overrides)
    return model.energy_joules(speed, **parameters)


class RotaryEnergyTests(unittest.TestCase):
    def test_hover_power_is_sum_of_profile_and_induced_power(self):
        self.assertEqual(float(toy_model().power_w(0.0)), 5.0)

    def test_forward_power_matches_hand_calculation(self):
        # At v=2: profile=8, induced=3*sqrt(sqrt(5)-2), drag=8 W.
        power = toy_model().power_w(2.0)
        self.assertAlmostEqual(float(power), 17.457604815269937, places=12)

    def test_paper_parameters_allow_forward_power_below_hover_power(self):
        model = RotaryWingModel(
            profile_power_w=79.86,
            induced_power_w=88.63,
            tip_speed_m_s=120.0,
            induced_velocity_m_s=4.03,
            drag_ratio=0.6,
            air_density_kg_m3=1.225,
            rotor_solidity=0.05,
            disc_area_m2=0.503,
        )
        power = model.power_w([0.0, 10.0, 25.0])
        self.assertAlmostEqual(power[0], 168.49, places=12)
        self.assertLess(power[1], power[0])
        self.assertGreater(power[2], power[1])

    def test_four_energy_terms_match_hand_calculation_in_joules(self):
        result = energy(toy_model(), [0.0, 0.0], poi_links=[2, 0], neighbor_links=[3, 0])
        np.testing.assert_allclose(result.flight_j, [10.0, 10.0])
        np.testing.assert_allclose(result.hover_service_j, [18.0, 15.0])
        np.testing.assert_allclose(result.neighbor_j, [7.5, 0.0])
        np.testing.assert_allclose(result.control_j, [7.5, 7.5])
        np.testing.assert_allclose(result.total_j, [43.0, 32.5])

    def test_no_links_still_costs_hover_and_control_energy(self):
        result = energy(toy_model(), poi_links=0, neighbor_links=0)
        self.assertEqual(float(result.hover_service_j), 15.0)
        self.assertEqual(float(result.neighbor_j), 0.0)
        self.assertEqual(float(result.control_j), 7.5)
        self.assertEqual(float(result.total_j), 32.5)

    def test_poi_transmit_cost_is_hover_only_and_neighbor_cost_is_whole_slot(self):
        result = energy(toy_model(), poi_links=3, neighbor_links=2,
                        flight_seconds=5.0, hover_seconds=25.0,
                        transmit_power_w=0.2, control_power_w=0.0)
        self.assertAlmostEqual(float(result.flight_j), 25.0)
        self.assertAlmostEqual(float(result.hover_service_j), 140.0)
        self.assertAlmostEqual(float(result.neighbor_j), 12.0)
        self.assertAlmostEqual(float(result.total_j), 177.0)

    def test_speed_changes_flight_energy_only(self):
        result = energy(toy_model(), [0.0, 2.0])
        np.testing.assert_allclose(result.flight_j, [10.0, 34.915209630539874])
        np.testing.assert_allclose(result.hover_service_j, [18.0, 18.0])
        np.testing.assert_allclose(result.neighbor_j, [7.5, 7.5])
        np.testing.assert_allclose(result.control_j, [7.5, 7.5])

    def test_doubling_phase_durations_doubles_every_energy_term(self):
        first = energy(toy_model(), [0.0, 2.0])
        second = energy(toy_model(), [0.0, 2.0], flight_seconds=4.0, hover_seconds=6.0)
        for name in ("flight_j", "hover_service_j", "neighbor_j", "control_j", "total_j"):
            np.testing.assert_allclose(getattr(second, name), 2 * getattr(first, name))

    def test_zero_phase_durations_cost_zero_energy(self):
        result = energy(toy_model(), [0.0, 2.0], flight_seconds=0.0, hover_seconds=0.0)
        for value in vars(result).values():
            np.testing.assert_array_equal(value, [0.0, 0.0])

    def test_high_speed_induced_term_remains_positive_without_cancellation(self):
        # Numerical stress fixture only: not an operational UAV speed.
        model = toy_model(profile_power_w=0.0, induced_power_w=1.0, drag_ratio=0.0)
        power = model.power_w(1e5)
        np.testing.assert_allclose(power, 1e-5, rtol=1e-12, atol=0)

    def test_power_preserves_array_shape_and_remains_finite(self):
        power = toy_model().power_w([[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(power.shape, (2, 2))
        self.assertTrue(np.isfinite(power).all())
        self.assertTrue((power >= 0).all())

    def test_invalid_speed_is_rejected(self):
        for speed in (-1.0, np.nan, np.inf):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                toy_model().power_w(speed)

    def test_invalid_rotor_parameters_are_rejected(self):
        for name, value in (
            ("profile_power_w", -1.0), ("induced_power_w", -1.0),
            ("tip_speed_m_s", 0.0), ("induced_velocity_m_s", 0.0),
            ("drag_ratio", -1.0), ("air_density_kg_m3", 0.0),
            ("rotor_solidity", 0.0), ("rotor_solidity", 1.1),
            ("disc_area_m2", 0.0), ("profile_power_w", np.nan),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                toy_model(**{name: value})

    def test_invalid_energy_times_counts_and_units_are_rejected(self):
        for name, value in (
            ("poi_links", -1), ("poi_links", 0.5), ("neighbor_links", np.nan),
            ("flight_seconds", -1.0), ("hover_seconds", -1.0),
            ("transmit_power_w", -1.0), ("control_power_w", np.inf),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                energy(toy_model(), **{name: value})
        with self.assertRaises(ValueError):
            energy(toy_model(), [0.0, 0.0], poi_links=[1, 2, 3])


if __name__ == "__main__":
    unittest.main()
