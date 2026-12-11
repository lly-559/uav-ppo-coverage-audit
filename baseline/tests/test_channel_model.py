"""Hand-checkable cases for paper equations (5) and (6)."""

import unittest

import numpy as np

from physics.channel import a2g_path_loss_db, los_probability


class ChannelModelTests(unittest.TestCase):
    def test_los_probability_includes_zero_distance_and_threshold(self):
        probability = los_probability(
            np.array([0.0, 10.0, 50.0]), d0_m=50.0, p1_m=200.0
        )
        np.testing.assert_array_equal(probability, [1.0, 1.0, 1.0])

    def test_los_probability_matches_hand_calculated_far_link(self):
        # r=100, d0=50, p1=200: 0.5 + exp(-0.5) * 0.5.
        probability = los_probability(100.0, d0_m=50.0, p1_m=200.0)
        self.assertAlmostEqual(float(probability), 0.8032653298563167, places=12)

    def test_los_probability_decreases_with_horizontal_distance(self):
        probability = los_probability(
            [0.0, 50.0, 100.0, 1000.0], d0_m=50.0, p1_m=200.0
        )
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        self.assertTrue(np.all(np.diff(probability[1:]) < 0))

    def test_path_loss_matches_hand_calculation_in_db(self):
        # h=100 m, d3D=100 m, fc=1 GHz: log10(h)=log10(d)=2.
        los, nlos = a2g_path_loss_db(
            100.0, height_m=100.0, carrier_frequency_hz=1e9
        )
        self.assertAlmostEqual(float(los), 73.4, places=12)
        self.assertAlmostEqual(float(nlos), 88.4, places=12)

    def test_doubling_frequency_adds_six_db_not_180_db(self):
        first = a2g_path_loss_db(
            [100.0, 500.0], height_m=100.0, carrier_frequency_hz=1e9
        )
        second = a2g_path_loss_db(
            [100.0, 500.0], height_m=100.0, carrier_frequency_hz=2e9
        )
        for low, high in zip(first, second):
            np.testing.assert_allclose(high - low, 6.020599913279625, atol=1e-12)

    def test_path_losses_increase_with_slant_distance(self):
        los, nlos = a2g_path_loss_db(
            [[100.0, 200.0], [500.0, 1000.0]],
            height_m=100.0,
            carrier_frequency_hz=2e9,
        )
        self.assertEqual(los.shape, (2, 2))
        self.assertEqual(nlos.shape, (2, 2))
        self.assertTrue(np.all(np.diff(los.ravel()) > 0))
        self.assertTrue(np.all(np.diff(nlos.ravel()) > 0))
        self.assertTrue(np.all(nlos >= los))

    def test_invalid_los_inputs_are_rejected(self):
        for distance in (-1.0, np.nan, np.inf):
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                los_probability(distance, d0_m=50.0, p1_m=200.0)
        for d0, p1 in ((0.0, 200.0), (50.0, 0.0), (np.nan, 200.0)):
            with self.subTest(d0=d0, p1=p1), self.assertRaises(ValueError):
                los_probability(100.0, d0_m=d0, p1_m=p1)

    def test_invalid_path_loss_geometry_and_units_are_rejected(self):
        for distance, height, frequency in (
            (99.0, 100.0, 1e9),
            (100.0, 0.0, 1e9),
            (100.0, 100.0, 0.0),
            (np.inf, 100.0, 1e9),
            (100.0, np.nan, 1e9),
        ):
            with self.subTest(distance=distance, height=height, frequency=frequency):
                with self.assertRaises(ValueError):
                    a2g_path_loss_db(
                        distance, height_m=height, carrier_frequency_hz=frequency
                    )


if __name__ == "__main__":
    unittest.main()
