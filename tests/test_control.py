import math
import unittest

from cooling.calibration import fit_linear
from cooling.controller import (
    CoolingController, DT_S, HORIZON, LIMIT_C, MIN_FAN, Sample, conventional, forecast,
)
from cooling.model import ThermalModel
from cooling.mpc import Tuning, plan, rollout


class PredictiveControlTests(unittest.TestCase):
    def test_rollout_matches_plant_and_finite_difference(self):
        model = ThermalModel()
        duties = (0.50, 0.63, 0.72, 0.49)
        workload = (35, 44, 44, 19)
        temperature = 38.5
        predicted = []
        for heat, fan in zip(workload, duties):
            temperature = model.advance(temperature, 24.0, heat, fan, DT_S)
            predicted.append(temperature)

        def evaluate(candidate):
            return rollout(model, 38.5, 24.0, workload, candidate, DT_S, 0.52, Tuning())

        _, peak, gradient = evaluate(duties)
        self.assertAlmostEqual(peak, max(predicted))
        for index, derivative in enumerate(gradient):
            left, right = list(duties), list(duties)
            left[index] -= 1e-5
            right[index] += 1e-5
            numerical = (evaluate(right)[0] - evaluate(left)[0]) / 2e-5
            self.assertAlmostEqual(derivative, numerical, places=5)

    def test_sequence_varies_and_respects_limits(self):
        model = ThermalModel()
        loads = (14,) * 6 + (48,) * 10 + (18,) * 8
        duties = plan(
            model, 37.0, 25.0, loads, dt=DT_S, previous_duty=0.4,
            warm_start=None, minimum_duty=MIN_FAN, limit_c=LIMIT_C, tuning=Tuning(),
        )
        self.assertIsNotNone(duties)
        self.assertEqual(len(duties), HORIZON)
        self.assertTrue(all(MIN_FAN <= duty <= 1.0 for duty in duties))
        self.assertGreater(max(duties) - min(duties), 0.10)
        value, peak, _ = rollout(model, 37, 25, loads, duties, DT_S, 0.4, Tuning())
        self.assertLess(peak, LIMIT_C)
        feasible_alternatives = []
        for duty in (0.25, 0.5, 0.75, 1.0):
            cost, peak, _ = rollout(model, 37, 25, loads, (duty,) * HORIZON, DT_S, 0.4, Tuning())
            if peak < LIMIT_C:
                feasible_alternatives.append(cost)
        self.assertLess(value, min(feasible_alternatives))

    def test_forecast_clips_and_has_no_future_input(self):
        self.assertEqual(forecast(50, 20), (50,) + (55,) * (HORIZON - 1))
        self.assertEqual(forecast(10, 40), (10,) + (0,) * (HORIZON - 1))
        self.assertEqual(forecast(24, None), (24,) * HORIZON)


class SupervisorTests(unittest.TestCase):
    def test_invalid_thermal_feedback_and_limit_take_priority(self):
        for sample in (
            Sample(math.nan, 24, math.nan), Sample(30, math.inf, 25),
            Sample(44, 24, 55), Sample(20, 24, 0),
        ):
            with self.subTest(sample=sample):
                command = CoolingController().command(sample)
                self.assertEqual((command.mode, command.fan), ("protective", 1.0))

    def test_workload_loss_restores_conventional_and_restarts_dwell(self):
        controller = CoolingController()
        sample = Sample(33, 24, 12)
        controller.command(sample)
        for repetitions in (3, 6):
            fault = controller.command(Sample(33, 24, 56))
            self.assertEqual((fault.mode, fault.fan), ("fallback", conventional(33)))
            self.assertIsNone(controller.warm_start)
            for _ in range(repetitions):
                self.assertEqual(controller.command(sample).mode, "fallback")
        self.assertEqual(controller.command(sample).mode, "predictive")

    def test_infeasible_seed_and_unexpected_temperature(self):
        command = CoolingController().command(Sample(43.9, 44, 55))
        self.assertEqual((command.mode, command.fan), ("protective", 1.0))
        controller = CoolingController()
        controller.command(Sample(33, 24, 20))
        self.assertEqual(controller.command(Sample(35, 24, 20)).mode, "fallback")


class CalibrationTests(unittest.TestCase):
    def test_affine_fit(self):
        calibration = fit_linear([(20, 21), (30, 32), (40, 43), (50, 54)])
        self.assertAlmostEqual(calibration.apply(35), 37.5)
        self.assertAlmostEqual(calibration.rmse, 0.0)

    def test_degenerate_or_nonfinite_fit(self):
        for data in ([(20, 21), (20, 22)], [(20, 21), (30, math.nan)]):
            with self.assertRaises(ValueError):
                fit_linear(data)


if __name__ == "__main__":
    unittest.main()
