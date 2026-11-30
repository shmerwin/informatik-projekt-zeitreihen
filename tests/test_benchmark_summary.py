"""Check der kompakten Vergleichstabelle."""

import unittest

import pandas as pd

from src.benchmark_summary import summary_table, to_markdown


class SummaryTests(unittest.TestCase):
    def test_shape_types_are_averaged_per_strength(self):
        rows = []
        for anomaly_type, f1 in [("spike", 1.0), ("dip", 0.5),
                                 ("level_shift", 0.0), ("drift", 0.5)]:
            for strength in ["0.5", "1.0", "2.0"]:
                rows.append({
                    "model": "a", "anomaly_type": anomaly_type,
                    "strength": strength, "incremental_event_f1": f1,
                    "raw_score_average_precision": 0.2,
                    "raw_score_roc_auc": 0.9,
                })
        rows.append({
            "model": "a", "anomaly_type": "stuck_at", "strength": "6_hours",
            "incremental_event_f1": 0.25, "raw_score_average_precision": 0.2,
            "raw_score_roc_auc": 0.9,
        })
        reports = {"a": {"results": {"noise_robustness": {"strengths": {
            "0.15": {"additional_false_alarm_rate": 0.001},
        }}}}}

        table = summary_table(pd.DataFrame(rows), reports)

        self.assertAlmostEqual(table.loc[0, "event_f1_0.5"], 0.5)
        self.assertAlmostEqual(table.loc[0, "event_f1_stuck_at"], 0.25)
        self.assertAlmostEqual(table.loc[0, "noise_false_alarm_rate"], 0.001)
        self.assertIn("| a | 0.500 | 0.500 | 0.500 | 0.250 |", to_markdown(table))


if __name__ == "__main__":
    unittest.main()
