import unittest

from cooling.commissioning import WATCHDOG_INTERVALS
from cooling.forecasting import DATASETS
from cooling.identification import identify
from cooling.resilience import commission
from cooling.validation import arrival_windows


class ResilienceTests(unittest.TestCase):
    def test_watchdog_survives_abrupt_controller_exit_and_closed_socket(self):
        rows = commission()
        self.assertEqual(len({row["plc_pid"] for row in rows}), 1)
        self.assertNotEqual(rows[0]["plc_pid"], rows[0]["controller_pid"])
        for phase in ("process_crash", "tcp_disconnection"):
            with self.subTest(phase=phase):
                expired = next(row for row in rows if row["phase"] == phase and row["watchdog"])
                self.assertEqual(expired["requested_duty_pct"], 100)
                self.assertEqual(expired["tick"] - expired["last_command_tick"], WATCHDOG_INTERVALS)
        restarted = next(row for row in rows if row["phase"] == "process_restart")
        self.assertNotEqual(rows[0]["controller_pid"], restarted["controller_pid"])
        self.assertEqual(rows[-1]["phase"], "tcp_reconnection")
        self.assertEqual(rows[-1]["watchdog"], 0)

    def test_arrival_windows_are_chronological_and_independent(self):
        windows = arrival_windows(DATASETS / "azure_input_5s.csv")
        self.assertEqual(list(windows), sorted(windows))
        self.assertEqual(
            [tokens.shape for tokens in windows.values()], [(4320, 3), (2160, 3), (2160, 3)]
        )

    def test_extra_excitation_improves_second_channel_on_original_holdout(self):
        *_, baseline = identify()
        *_, joint = identify(auxiliary=DATASETS / "tclab_random_steps.csv")
        self.assertEqual(joint["holdout_samples"], baseline["holdout_samples"])
        self.assertGreater(joint["fit_samples"], baseline["fit_samples"])
        self.assertLess(joint["holdout_mae_t2_c"], baseline["holdout_mae_t2_c"])


if __name__ == "__main__":
    unittest.main()
