from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class ThermalModel:
    capacitance_j_k: float = 360.0
    natural_w_k: float = 0.6
    forced_w_k: float = 3.2

    def advance(self, temperature_c, ambient_c, heat_w, fan, dt_s):
        conductance = self.natural_w_k + self.forced_w_k * fan
        equilibrium = ambient_c + heat_w / conductance
        return equilibrium + (temperature_c - equilibrium) * exp(
            -conductance * dt_s / self.capacitance_j_k
        )


def fan_power_w(fan):
    return 0.5 + 9.5 * fan ** 3
