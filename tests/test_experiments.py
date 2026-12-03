import unittest

from cooling.envelope import sweep
from cooling.simulation import metrics, run


class ExperimentTests(unittest.TestCase):
    def test_nominal_replay_is_deterministic(self):
        first = run("nominal", True)
        self.assertEqual(first, run("nominal", True))
        self.assertEqual(len(first), 481)
        self.assertEqual(first[-1].command_mode, "endpoint")
        self.assertIsNone(first[-1].fan)

    def test_paired_tradeoffs_and_energy_integration(self):
        for scenario in ("nominal", "telemetry_loss", "reduced_airflow"):
            with self.subTest(scenario=scenario):
                baseline, predictive = run(scenario, False), run(scenario, True)
                inputs = lambda rows: [(r.time_s, r.heat_w, r.ambient_c) for r in rows]
                self.assertEqual(inputs(baseline), inputs(predictive))
                base_metrics, result = metrics(baseline), metrics(predictive)
                energy = sum(r.cooling_w * 5 / 3600 for r in predictive[:-1])
                self.assertAlmostEqual(result["cooling_wh"], energy, places=4)
                self.assertEqual(result["samples_at_or_above_limit"], 0)
                self.assertLess(result["degree_minutes_above_target"], base_metrics["degree_minutes_above_target"])
                self.assertGreater(result["cooling_wh"], base_metrics["cooling_wh"])

    def test_dropout_modes_and_recovery(self):
        trace = {entry.time_s: entry for entry in run("telemetry_loss", True)}
        for time in range(815, 885, 5):
            self.assertEqual(trace[time].command_mode, "fallback")
        for time in range(1810, 1840, 5):
            self.assertEqual(trace[time].command_mode, "protective")
            self.assertEqual(trace[time].fan, 1.0)
        for time in range(1840, 1870, 5):
            self.assertEqual(trace[time].command_mode, "fallback")
        for time in (885, 1870):
            self.assertEqual(trace[time].command_mode, "predictive")

    def test_envelope_contains_capacity_failures(self):
        records = list(sweep())
        self.assertEqual(len(records), 50)
        cases = {(r["airflow_fraction"], r["ambient_offset_c"], r["method"]): r for r in records}
        self.assertEqual(len(cases), 50)
        for method in ("conventional", "predictive"):
            self.assertGreater(cases[1.0, 0, method]["thermal_margin_c"], 0)
            stressed = cases[0.6, 8, method]
            self.assertLess(stressed["thermal_margin_c"], 0)
            self.assertGreater(stressed["samples_at_or_above_limit"], 0)


if __name__ == "__main__":
    unittest.main()
