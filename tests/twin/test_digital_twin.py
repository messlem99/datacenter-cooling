import unittest

import numpy as np

from cooling.campaign import thermal_match
from cooling.commissioning import COMMAND_ADDRESS, VirtualPLC, simulate
from cooling.controller import DT_S
from cooling.forecasting import WorkloadModel, fit_workload, read_workload
from cooling.identification import identify
from cooling.modbus import Client, RegisterBank, virtual_device
from cooling.twin import POWER_SCALE_W, PLENUM_CAPACITANCE_J_K, DataCenterTwin


class ThermalTwinTests(unittest.TestCase):
    def test_energy_balance_for_one_interval(self):
        twin = DataCenterTwin()
        loads = (30, 52, 18)

        def stored_energy():
            return PLENUM_CAPACITANCE_J_K * twin.supply_c + sum(
                rack.core_c * spec.capacitance_j_k + rack.exhaust_c * 15_000
                for rack, spec in zip(twin.racks, twin.specs, strict=True)
            )

        before = stored_energy()
        power = twin.step(loads, (0.3, 0.5, 0.7), time_s=20)
        expected = DT_S * (sum(loads) * POWER_SCALE_W + power.fan_w - power.coil_thermal_w)
        self.assertAlmostEqual(stored_energy() - before, expected, places=6)

    def test_independent_thermal_trip_latches(self):
        twin = DataCenterTwin()
        twin.racks[0].core_c = 46.0
        power = twin.step((30, 30, 30), (1.0, 1.0, 1.0), time_s=0)
        self.assertTrue(twin.racks[0].heat_isolated)
        self.assertEqual(power.compute_w, 60 * POWER_SCALE_W)
        twin.racks[0].core_c = 30.0
        power = twin.step((30, 30, 30), (1.0, 1.0, 1.0), time_s=5)
        self.assertEqual(power.compute_w, 60 * POWER_SCALE_W)

    def test_data_partitions_and_fit_outputs(self):
        tokens = read_workload()
        power, train, validation, model, scores = fit_workload(tokens)
        self.assertEqual(len(tokens), 4320)
        self.assertEqual((train, validation), (2592, 3456))
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(s["origins"] > 2000 for s in scores))
        before = model.forecast(power[validation - 12 : validation, 0])
        modified = power.copy()
        modified[validation:] = 55
        after = model.forecast(modified[validation - 12 : validation, 0])
        np.testing.assert_array_equal(before, after)
        self.assertTrue(np.all((before >= 0) & (before <= 55)))

    def test_identification_free_run_has_bounded_finite_parameters(self):
        data, split, parameters, estimate, stats = identify()
        self.assertTrue(stats["converged"])
        self.assertGreater(len(data) - split, 150)
        self.assertTrue(np.all(parameters >= 0))
        self.assertTrue(np.isfinite(estimate).all())
        np.testing.assert_array_almost_equal(estimate[0], data[split, 3:5])

    def test_energy_comparison_rejects_nonmatching_thermal_result(self):
        reference = dict(peak_c=37.5, limit_samples=0, exposure_c_min=0)
        self.assertTrue(thermal_match(reference, dict(reference, peak_c=37.7), 1))
        self.assertFalse(thermal_match(reference, dict(reference, peak_c=38.2), 1))
        self.assertFalse(thermal_match(reference, dict(reference, limit_samples=1), 1))


class CommissioningTests(unittest.TestCase):
    def test_modbus_transactions_and_read_only_telemetry(self):
        bank = RegisterBank()
        bank.write(0, (22, 3600, 2400))
        with virtual_device(bank) as address:
            client = Client(address)
            try:
                self.assertEqual(client.read(0, 3), (22, 3600, 2400))
                client.write(COMMAND_ADDRESS, (22, 55))
                self.assertEqual(bank.read(COMMAND_ADDRESS, 2), (22, 55))
                with self.assertRaises(ConnectionError):
                    client.write(0, (2,))
                self.assertEqual(client.read(0, 1), (22,))
            finally:
                client.close()

    def test_watchdog_rejects_repeated_and_late_duty(self):
        plc = VirtualPLC(DataCenterTwin().racks)
        plc.bank.write(COMMAND_ADDRESS, (4, 50, 50, 50))
        self.assertEqual(plc.consume(4), ((0.5, 0.5, 0.5), False))
        plc.bank.write(COMMAND_ADDRESS, (3, 25, 25, 25))
        self.assertEqual(plc.consume(5), ((0.5, 0.5, 0.5), False))
        self.assertEqual(plc.consume(6), ((1.0, 1.0, 1.0), True))
        plc.bank.write(COMMAND_ADDRESS, (6, 40, 40, 40))
        self.assertEqual(plc.consume(6), ((0.4, 0.4, 0.4), False))

    def test_faults_over_real_modbus_tcp(self):
        model = WorkloadModel(1).fit(np.full((40, 3), 23.0))
        loads = np.full((80, 3), 23.0)
        stats, trace = simulate(loads, "mpc_ridge", 37, model, faults=True, network=True)
        self.assertEqual(stats["limit_samples"], 0)
        lookup = {(r["time_s"], r["rack"]): r for r in trace}
        self.assertEqual(lookup[80, 2]["mode"], "protective")
        self.assertEqual(lookup[115, 2]["mode"], "fallback")
        self.assertEqual(lookup[145, 2]["mode"], "mpc")
        self.assertEqual(lookup[180, 1]["watchdog"], 1)
        self.assertEqual(lookup[220, 1]["watchdog"], 0)
        self.assertLessEqual(lookup[265, 1]["applied_duty"], 0.38)
        self.assertTrue(lookup[265, 1]["actuator_fault"])


if __name__ == "__main__":
    unittest.main()
