"""Rack control policies with a common safety supervisor."""

from dataclasses import dataclass
from math import isfinite

from .controller import Command, DT_S, LIMIT_C, MIN_FAN, conventional
from .forecasting import predict
from .mpc import Tuning, plan
from .twin import SLEW_PER_INTERVAL, slew


@dataclass(frozen=True)
class PIDGains:
    proportional: float = 0.10
    integral_per_s: float = 0.0013
    derivative_s: float = 0.55


class RackController:
    def __init__(self, spec, policy, target_c, workload_model, gains=PIDGains()):
        self.model = spec.predictor()
        self.gains = gains
        self.policy = policy
        self.target_c = target_c
        self.workload_model = workload_model
        self.history = []
        self.prior_duty = MIN_FAN
        self.prior_temperature = None
        self.filtered_rate = 0.0
        self.integral = 0.0
        self.sequence = None
        self.recovery = 0

    def command(self, temperature, ambient, heat, actual_duty):
        self.prior_duty = max(MIN_FAN, actual_duty)
        thermal_ok = (
            isfinite(temperature)
            and isfinite(ambient)
            and 10 <= temperature <= 100
            and 5 <= ambient <= 70
        )
        workload_ok = isfinite(heat) and 0 <= heat <= 55
        if workload_ok:
            self.history = (self.history + [heat])[-12:]
        else:
            self.history.clear()

        if not thermal_ok or temperature >= LIMIT_C:
            self.recovery = 6
            return self.fallback(1.0, "protective")
        if not workload_ok:
            self.recovery = 6
            return self.fallback(conventional(temperature), "fallback")
        if self.recovery:
            self.recovery -= 1
            return self.fallback(conventional(temperature), "fallback")
        if self.policy == "pid":
            return Command(self.pid(temperature, ambient, heat), "pid")

        history = ([heat] * max(0, 12 - len(self.history))) + self.history
        method = self.policy.removeprefix("mpc_")
        sequence = plan(
            self.model,
            temperature,
            ambient,
            (heat, *predict(history, method, self.workload_model)[:23]),
            dt=DT_S,
            previous_duty=self.prior_duty,
            warm_start=self.sequence,
            minimum_duty=MIN_FAN,
            limit_c=LIMIT_C,
            tuning=Tuning(tracking_target_c=self.target_c),
            max_move=SLEW_PER_INTERVAL,
        )
        if sequence is None:
            self.recovery = 6
            return self.fallback(1.0, "protective")
        self.sequence = sequence[1:] + sequence[-1:]
        return Command(sequence[0], "mpc")

    def fallback(self, duty, mode):
        self.sequence = None
        self.integral = self.filtered_rate = 0.0
        self.prior_temperature = None
        return Command(duty, mode)

    def pid(self, temperature, ambient, heat):
        feedback = temperature - self.target_c
        conductance = heat / max(2.0, self.target_c - ambient)
        feedforward = (conductance - self.model.natural_w_k) / self.model.forced_w_k
        feedforward = max(MIN_FAN, min(1.0, feedforward))
        if self.prior_temperature is not None:
            rate = (temperature - self.prior_temperature) / DT_S
            self.filtered_rate = 0.65 * self.filtered_rate + 0.35 * rate
        self.prior_temperature = temperature
        requested = (
            feedforward
            + self.gains.proportional * feedback
            + self.integral
            + self.gains.derivative_s * self.filtered_rate
        )
        duty = slew(requested, self.prior_duty)
        self.integral = max(
            -0.45,
            min(
                0.45,
                self.integral
                + self.gains.integral_per_s * DT_S * feedback
                + 0.30 * (duty - requested),
            ),
        )
        return duty
