"""Checks für das CUSUM auf Prognoseresiduen."""

import unittest

import numpy as np
import pandas as pd

from src.cusum import cusum_scores, cusum_statistic, standardized_residuals


def hours(count, start="2026-06-01"):
    return pd.date_range(start, periods=count, freq="1h", tz="UTC").to_numpy(
        dtype="datetime64[us]"
    )


class CusumTests(unittest.TestCase):
    def test_small_persistent_shift_accumulates_while_noise_does_not(self):
        z = np.r_[np.zeros(10), np.full(10, 1.0)]
        statistic = cusum_statistic(z, np.repeat("A", 20), hours(20))
        np.testing.assert_array_equal(statistic[:10], 0)
        np.testing.assert_allclose(statistic[10:], 0.5 * np.arange(1, 11))
        # Eine einzelne kleine Abweichung unterhalb von k bleibt folgenlos.
        self.assertEqual(
            cusum_statistic([0.4, -0.4, 0.4], ["A"] * 3, hours(3)).max(), 0
        )

    def test_both_directions_are_detected(self):
        statistic = cusum_statistic(np.full(4, -1.5), ["A"] * 4, hours(4))
        np.testing.assert_allclose(statistic, [1, 2, 3, 4])

    def test_reset_on_sensor_change_time_gap_and_long_missing_stretch(self):
        times = np.r_[hours(3), hours(3, "2026-06-01T10:00")]
        statistic = cusum_statistic(np.full(6, 1.5), ["A"] * 6, times)
        np.testing.assert_allclose(statistic, [1, 2, 3, 1, 2, 3])
        statistic = cusum_statistic(np.full(4, 1.5), ["A", "A", "B", "B"], hours(4))
        np.testing.assert_allclose(statistic, [1, 2, 1, 2])

        short = np.r_[1.5, 1.5, np.full(2, np.nan), 1.5]
        statistic = cusum_statistic(short, ["A"] * 5, hours(5), max_hold=6)
        np.testing.assert_allclose(statistic, [1, 2, np.nan, np.nan, 3])
        long = np.r_[1.5, 1.5, np.full(7, np.nan), 1.5]
        statistic = cusum_statistic(long, ["A"] * 10, hours(10), max_hold=6)
        self.assertEqual(statistic[-1], 1)

    def test_restart_after_signal_shortens_the_tail(self):
        z = np.r_[np.full(4, 3.0), np.zeros(6)]
        plain = cusum_statistic(z, ["A"] * 10, hours(10))
        restarted = cusum_statistic(z, ["A"] * 10, hours(10), restart_threshold=4.0)
        # Ohne Neustart bleibt die Summe noch Stunden nach dem Ereignis hoch.
        self.assertGreater(plain[-1], 4.0)
        np.testing.assert_allclose(restarted[:4], [2.5, 5.0, 2.5, 5.0])
        np.testing.assert_array_equal(restarted[4:], 0)

    def test_residual_is_signed_and_scaled_by_interval_width(self):
        prediction = np.zeros((2, 2, 3))
        prediction[:, 0] = [[8, 10, 12], [8, 10, 12]]
        actual = np.array([[14.0, 0], [9.0, 0]])
        z = standardized_residuals(
            actual, prediction, {"minimum_width": [0.05, 0.05]}
        )
        np.testing.assert_allclose(z, [1.0, -0.25])

    def test_combined_score_keeps_strong_single_spikes(self):
        class Model:
            def predict(self, inputs, **_):
                output = np.zeros((len(inputs["history"]), 2, 3), "float32")
                output[:, :, 0], output[:, :, 2] = -1, 1
                return output

        count = 5
        data = {
            "history": np.zeros((count, 24, 8), "float32"),
            "future": np.zeros((count, 12), "float32"),
            "sensor_id": np.zeros((count, 1), "int32"),
            "y_scaled": np.array([[0, 0], [0, 0], [6, 0], [0, 0], [0, 0]], float),
            "observed": np.ones(count, bool),
            "sensor": np.repeat("A", count),
            "time": hours(count),
        }
        bundle = {
            "calibrator": {"minimum_width": [0.05, 0.05], "scores": [0.0, 1.0]},
            "cusum": {
                "allowance": 0.5, "residual_center": 0.0, "residual_scale": 1.0,
                "point_normalizer": 1.0, "cusum_normalizer": 10.0,
                "variant": "kombi",
            },
        }
        combined = cusum_scores(data, Model(), bundle)
        # Punkt-Score der Spitze: (6 - 1) / 2 = 2,5; CUSUM normiert nur 0,25.
        self.assertAlmostEqual(combined[2], 2.5)
        bundle["cusum"]["variant"] = "cusum"
        self.assertAlmostEqual(cusum_scores(data, Model(), bundle)[2], 2.5)


if __name__ == "__main__":
    unittest.main()
