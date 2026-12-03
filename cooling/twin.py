"""Coupled rack, air plenum, and cooling-coil model."""

from dataclasses import dataclass
from math import sin

from .controller import DT_S, MIN_FAN
from .model import ThermalModel


CP_J_KG_K = 1006.0
POWER_SCALE_W = 250.0
SLEW_PER_INTERVAL = 0.24
CHILLER_MAX_W = 59_000.0
PLENUM_CAPACITANCE_J_K = 56_000.0
TRIP_C = 46.0


@dataclass(frozen=True)
class RackSpec:
    capacitance_j_k: float
    conductance_idle_w_k: float
    conductance_fan_w_k: float
    airflow_kg_s: float
    recirculation: float
    fan_rating_w: float

    def predictor(self):
        return ThermalModel(
            self.capacitance_j_k / POWER_SCALE_W,
            self.conductance_idle_w_k / POWER_SCALE_W,
            0.90 * self.conductance_fan_w_k / POWER_SCALE_W,
        )


RACKS = (
    RackSpec(103_000, 180, 945, 1.35, 0.08, 430),
    RackSpec(116_000, 200, 990, 1.22, 0.12, 465),
    RackSpec(135_000, 170, 995, 1.45, 0.16, 490),
)


@dataclass
class RackState:
    core_c: float = 33.0
    exhaust_c: float = 25.0
    duty: float = MIN_FAN
    heat_isolated: bool = False


@dataclass(frozen=True)
class CoolingPower:
    fan_w: float
    coil_electrical_w: float
    coil_thermal_w: float
    compute_w: float

    @property
    def total_w(self):
        return self.fan_w + self.coil_electrical_w


def slew(duty, previous):
    return min(1.0, previous + SLEW_PER_INTERVAL, max(MIN_FAN, previous - SLEW_PER_INTERVAL, duty))


class DataCenterTwin:
    def __init__(self, specs=RACKS, *, coil_max_w=CHILLER_MAX_W):
        self.specs = tuple(specs)
        self.racks = [RackState() for _ in self.specs]
        self.supply_c = 20.0
        self.coil_max_w = coil_max_w

    def step(self, heat, demands, time_s, airflow=None, caps=None):
        airflow = airflow if airflow is not None else (1.0,) * len(self.specs)
        caps = caps if caps is not None else (1.0,) * len(self.specs)
        outdoor_c = 28 + 4 * sin(time_s / 2300)
        supply_target_c = 19.5
        for rack, demand, cap in zip(self.racks, demands, caps, strict=True):
            rack.duty = min(cap, slew(demand, rack.duty))
        coil_sum = coil_power_sum = fan_sum = compute_sum = 0.0
        for _ in range(DT_S):
            return_energy = total_flow = fan_w = 0.0
            for rack, spec, load, loss in zip(self.racks, self.specs, heat, airflow, strict=True):
                if rack.core_c >= TRIP_C:
                    rack.heat_isolated = True
                active_heat = 0.0 if rack.heat_isolated else POWER_SCALE_W * load
                compute_sum += active_heat
                flow = spec.airflow_kg_s * (0.25 + 0.75 * rack.duty) * loss
                exchange = spec.conductance_idle_w_k + spec.conductance_fan_w_k * rack.duty * loss
                heat_to_air = exchange * (rack.core_c - rack.exhaust_c)
                watts = spec.fan_rating_w * (0.08 + 0.92 * rack.duty**3)
                fresh_flow = flow * (1 - spec.recirculation)
                rack.core_c += (active_heat - heat_to_air) / spec.capacitance_j_k
                # The recirculated flow returns to the same well-mixed rack air node.
                exhaust_heat = fresh_flow * CP_J_KG_K * (rack.exhaust_c - self.supply_c)
                rack.exhaust_c += (heat_to_air + watts - exhaust_heat) / 15_000.0
                total_flow += fresh_flow
                return_energy += exhaust_heat
                fan_w += watts
            coil_w = min(
                self.coil_max_w,
                max(
                    0.0, return_energy + total_flow * CP_J_KG_K * (self.supply_c - supply_target_c)
                ),
            )
            self.supply_c += (return_energy - coil_w) / PLENUM_CAPACITANCE_J_K
            cop = min(5.5, max(2.0, 5.2 - 0.075 * (outdoor_c - self.supply_c)))
            fan_sum += fan_w
            coil_sum += coil_w
            coil_power_sum += coil_w / cop
        return CoolingPower(
            fan_sum / DT_S, coil_power_sum / DT_S, coil_sum / DT_S, compute_sum / DT_S
        )
