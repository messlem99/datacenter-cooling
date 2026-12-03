from dataclasses import dataclass

from .model import ThermalModel
from .mpc import Tuning, plan


DT_S = 5
TARGET_C = 38.0
LIMIT_C = 44.0
MIN_FAN = 0.25
MAX_HEAT_W = 55.0
HORIZON = 24


@dataclass(frozen=True)
class Sample:
    temperature_c: float
    ambient_c: float
    heat_w: float

    def thermal_available(self):
        return (
            -10 <= self.ambient_c <= 45
            and self.ambient_c - 3 <= self.temperature_c <= 100
        )

    def workload_available(self):
        return 0 <= self.heat_w <= MAX_HEAT_W


@dataclass(frozen=True)
class Command:
    fan: float
    mode: str


def conventional(temperature_c):
    return min(1.0, max(MIN_FAN, MIN_FAN + (temperature_c - 33.0) / 10.0))


def forecast(current_w, previous_w):
    trend_w = 0.0 if previous_w is None else current_w - previous_w
    return tuple(
        min(MAX_HEAT_W, max(0.0, current_w + trend_w * min(k, 4)))
        for k in range(HORIZON)
    )


class CoolingController:
    def __init__(self, predictive=True, *, tuning=Tuning()):
        self.predictive = predictive
        self.model = ThermalModel()
        self.tuning = tuning
        self.warm_start = None
        self.previous_heat_w = None
        self.expected_temperature_c = None
        self.last_fan = MIN_FAN
        self.recovery_samples = 0

    def predictive_fan(self, sample, workload):
        sequence = plan(
            self.model, sample.temperature_c, sample.ambient_c, workload,
            dt=DT_S, previous_duty=self.last_fan, warm_start=self.warm_start,
            minimum_duty=MIN_FAN, limit_c=LIMIT_C, tuning=self.tuning,
        )
        if sequence is None:
            return None
        self.warm_start = sequence[1:] + sequence[-1:]
        return sequence[0]

    def command(self, sample):
        thermal_available = sample.thermal_available()
        workload_available = sample.workload_available()
        expected = self.expected_temperature_c
        residual_ok = expected is None or abs(sample.temperature_c - expected) <= 0.9
        if not thermal_available or sample.temperature_c >= LIMIT_C:
            self.recovery_samples = 6
            result = Command(1.0, "protective")
        elif not self.predictive:
            result = Command(conventional(sample.temperature_c), "conventional")
        elif not workload_available or not residual_ok:
            self.recovery_samples = 6
            result = Command(conventional(sample.temperature_c), "fallback")
        elif self.recovery_samples:
            self.recovery_samples -= 1
            result = Command(conventional(sample.temperature_c), "fallback")
        else:
            workload = forecast(sample.heat_w, self.previous_heat_w)
            fan = self.predictive_fan(sample, workload)
            if fan is None:
                self.recovery_samples = 6
                result = Command(1.0, "protective")
            else:
                result = Command(fan, "predictive")
        if result.mode != "predictive":
            self.warm_start = None
        self.last_fan = result.fan
        self.previous_heat_w = sample.heat_w if workload_available else None
        self.expected_temperature_c = None
        if thermal_available and workload_available:
            self.expected_temperature_c = self.model.advance(
                sample.temperature_c, sample.ambient_c, sample.heat_w, result.fan, DT_S
            )
        return result
