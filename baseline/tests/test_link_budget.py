"""Small analytic checks for interference, spectral efficiency and delay."""

import unittest

import numpy as np

from physics.channel import a2g_link_metrics


def calculate(p_los, los_db, nlos_db, physical, **overrides):
    parameters = {
        "transmit_power_w": 1.0,
        "noise_power_w": 1.0,
        "bandwidth_hz": 10.0,
        "packet_bits": 1.0,
        "delay_threshold_seconds": 0.2,
    }
    parameters.update(overrides)
    return a2g_link_metrics(p_los, los_db, nlos_db, physical, **parameters)


class LinkBudgetTests(unittest.TestCase):
    def test_single_link_has_no_self_interference(self):
        result = calculate([[1.0]], [[0.0]], [[0.0]], [[True]])
        np.testing.assert_array_equal(result.interference_w, [[0.0]])
        np.testing.assert_allclose(result.sinr_los, [[1.0]])
        np.testing.assert_allclose(result.sinr_nlos, [[1.0]])
        np.testing.assert_allclose(result.spectral_efficiency, [[1.0]])
        np.testing.assert_allclose(result.rate_bps, [[10.0]])
        np.testing.assert_allclose(result.delay_seconds, [[0.1]])
        self.assertTrue(result.success[0, 0])

    def test_second_identical_uav_decreases_sinr_and_rate(self):
        result = calculate([[1.0], [1.0]], [[0.0], [0.0]], [[0.0], [0.0]],
                           [[True], [True]])
        np.testing.assert_allclose(result.interference_w, [[1.0], [1.0]])
        np.testing.assert_allclose(result.sinr_los, [[0.5], [0.5]])
        np.testing.assert_allclose(result.rate_bps, 5.849625007211562)

    def test_los_nlos_efficiencies_are_weighted_after_logarithm(self):
        # 0.5 * log2(2) + 0.5 * log2(1.01), not log2(1 + 0.505).
        result = calculate([[0.5]], [[0.0]], [[20.0]], [[True]])
        np.testing.assert_allclose(result.sinr_los, [[1.0]])
        np.testing.assert_allclose(result.sinr_nlos, [[0.01]])
        np.testing.assert_allclose(result.spectral_efficiency, [[0.507177646488535]])

    def test_interferer_power_uses_los_nlos_probabilities(self):
        # Each interfering link: 0.5 * 2 W + 0.5 * 0.2 W = 1.1 W.
        result = calculate([[0.5], [0.5]], [[0.0], [0.0]], [[10.0], [10.0]],
                           [[True], [True]], transmit_power_w=2.0, noise_power_w=0.9)
        np.testing.assert_allclose(result.interference_w, [[1.1], [1.1]])
        np.testing.assert_allclose(result.sinr_los, [[1.0], [1.0]])
        np.testing.assert_allclose(result.sinr_nlos, [[0.1], [0.1]])
        np.testing.assert_allclose(result.spectral_efficiency, 0.5687517618749676)

    def test_inactive_uav_does_not_interfere_or_succeed(self):
        first = calculate([[1.0], [1.0]], [[0.0], [0.0]], [[0.0], [0.0]],
                          [[True], [False]])
        changed = calculate([[1.0], [1.0]], [[0.0], [100.0]], [[0.0], [100.0]],
                            [[True], [False]])
        np.testing.assert_array_equal(first.interference_w, [[0.0], [1.0]])
        np.testing.assert_array_equal(first.rate_bps, changed.rate_bps)
        self.assertEqual(first.rate_bps[1, 0], 0.0)
        self.assertTrue(np.isinf(first.delay_seconds[1, 0]))
        self.assertFalse(first.success[1, 0])

    def test_all_uncovered_pois_have_no_successful_links(self):
        result = calculate([[1.0, 1.0]], [[0.0, 0.0]], [[0.0, 0.0]],
                           [[False, False]])
        np.testing.assert_array_equal(result.interference_w, [[0.0, 0.0]])
        np.testing.assert_array_equal(result.rate_bps, [[0.0, 0.0]])
        self.assertTrue(np.isinf(result.delay_seconds).all())
        self.assertFalse(result.success.any())

    def test_more_interference_increases_delay(self):
        alone = calculate([[1.0]], [[0.0]], [[0.0]], [[True]])
        crowded = calculate([[1.0], [1.0], [1.0]], [[0.0], [0.0], [0.0]],
                            [[0.0], [0.0], [0.0]], [[True], [True], [True]])
        self.assertLess(crowded.rate_bps[0, 0], alone.rate_bps[0, 0])
        self.assertGreater(crowded.delay_seconds[0, 0], alone.delay_seconds[0, 0])
        self.assertTrue(alone.success[0, 0])
        self.assertFalse(crowded.success[0, 0])

    def test_delay_threshold_is_strict_and_uses_seconds(self):
        for bits, expected_success in ((0.5, True), (1.0, False), (2.0, False)):
            with self.subTest(bits=bits):
                result = calculate([[1.0]], [[0.0]], [[0.0]], [[True]],
                                   packet_bits=bits, delay_threshold_seconds=0.1)
                self.assertEqual(bool(result.success[0, 0]), expected_success)

    def test_zero_transmit_power_is_a_failed_link_without_nan(self):
        result = calculate([[0.5]], [[0.0]], [[10.0]], [[True]], transmit_power_w=0.0)
        self.assertEqual(result.rate_bps[0, 0], 0.0)
        self.assertEqual(result.sinr_los[0, 0], 0.0)
        self.assertTrue(np.isinf(result.delay_seconds[0, 0]))
        self.assertFalse(result.success[0, 0])

    def test_extremely_large_loss_is_a_failed_link_without_nan(self):
        result = calculate([[0.5]], [[4000.0]], [[4000.0]], [[True]])
        self.assertTrue(np.isfinite(result.sinr_los).all())
        self.assertTrue(np.isfinite(result.rate_bps).all())
        self.assertTrue(np.isinf(result.delay_seconds).all())
        self.assertFalse(result.success.any())

    def test_weak_interferer_survives_subtraction_of_strong_own_signal(self):
        result = calculate([[1.0], [1.0]], [[0.0], [160.0]], [[0.0], [160.0]],
                           [[True], [True]], noise_power_w=1e-18)
        np.testing.assert_allclose(result.interference_w[0, 0], 1e-16,
                                   rtol=1e-12, atol=0)

    def test_each_output_keeps_uav_and_poi_axes(self):
        for shape in ((1, 1), (3, 5), (2, 0)):
            with self.subTest(shape=shape):
                result = calculate(np.ones(shape), np.zeros(shape), np.zeros(shape),
                                   np.ones(shape, dtype=bool))
                for value in vars(result).values():
                    self.assertEqual(value.shape, shape)

    def test_invalid_shapes_probabilities_and_units_are_rejected(self):
        for probability in (-0.1, 1.1, np.nan):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                calculate([[probability]], [[0.0]], [[0.0]], [[True]])
        with self.assertRaises(ValueError):
            calculate([[1.0]], [[0.0, 0.0]], [[0.0]], [[True]])
        with self.assertRaises(ValueError):
            calculate([1.0], [0.0], [0.0], [True])
        for name, bad_value in (
            ("transmit_power_w", -1.0), ("transmit_power_w", np.inf),
            ("noise_power_w", 0.0), ("bandwidth_hz", 0.0),
            ("packet_bits", 0.0), ("delay_threshold_seconds", 0.0),
        ):
            with self.subTest(name=name, value=bad_value), self.assertRaises(ValueError):
                calculate([[1.0]], [[0.0]], [[0.0]], [[True]], **{name: bad_value})
        for loss in (np.nan, np.inf, -1.0):
            with self.subTest(loss=loss), self.assertRaises(ValueError):
                calculate([[1.0]], [[loss]], [[0.0]], [[True]])


if __name__ == "__main__":
    unittest.main()
