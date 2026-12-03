import argparse
import csv
from dataclasses import asdict, dataclass
from math import isfinite, nan, sin
from pathlib import Path
from statistics import pstdev

from .controller import CoolingController, DT_S, LIMIT_C, Sample, TARGET_C
from .model import ThermalModel, fan_power_w
from .mpc import Tuning


DURATION_S = 2400
NOMINAL_AMBIENT_C = 24.0
AMBIENT_AMPLITUDE_C = 1.7
LOAD_PROFILE = (
    (0, 10), (300, 39), (560, 20), (750, 49), (1000, 15),
    (1250, 44), (1550, 26), (1740, 51), (2080, 12),
)


@dataclass(frozen=True)
class Record:
    time_s: int
    command_mode: str
    heat_w: float
    ambient_c: float
    temperature_c: float
    measured_temperature_c: float | None
    reported_heat_w: float | None
    fan: float | None
    cooling_w: float | None


def workload(time_s):
    return next(heat for start, heat in reversed(LOAD_PROFILE) if time_s >= start)


def run(scenario, predictive, *, ambient_offset_c=0.0, airflow_fraction=1.0, tuning=Tuning()):
    controller = CoolingController(predictive, tuning=tuning)
    plant = ThermalModel(400.0, 0.55, 3.0 * airflow_fraction)
    temperature = 30.0
    trace = []
    for time in range(0, DURATION_S, DT_S):
        heat = workload(time)
        ambient = (
            NOMINAL_AMBIENT_C + ambient_offset_c + AMBIENT_AMPLITUDE_C * sin(time / 385.0)
        )
        reading = temperature + 0.08 * sin(time * 0.29)
        reported_heat = heat
        if scenario == "telemetry_loss":
            if 815 <= time < 855:
                reported_heat = nan
            if 1810 <= time < 1840:
                reading = nan
        active_plant = plant
        if scenario == "reduced_airflow" and 750 <= time < 1000:
            active_plant = ThermalModel(400.0, 0.55, 2.2 * airflow_fraction)
        command = controller.command(Sample(reading, ambient, reported_heat))
        cooling_w = fan_power_w(command.fan)
        trace.append(Record(
            time, command.mode, heat, ambient, temperature,
            reading if isfinite(reading) else None,
            reported_heat if isfinite(reported_heat) else None,
            command.fan, cooling_w,
        ))
        temperature = active_plant.advance(temperature, ambient, heat, command.fan, DT_S)
    trace.append(Record(DURATION_S, "endpoint", heat, ambient, temperature, None, None, None, None))
    return trace


def metrics(trace):
    intervals = trace[:-1]
    temperatures = [row.temperature_c for row in trace]
    start = next(index for index, row in enumerate(intervals) if row.time_s == 750)
    initial_fan = intervals[start - 1].fan
    response = next(
        (row.time_s - 750 for row in intervals[start:] if row.time_s < 1000
         and row.fan >= initial_fan + 0.10 - 1e-9),
        "not_reached",
    )
    return {
        "cooling_wh": round(sum(row.cooling_w * DT_S for row in intervals) / 3600, 4),
        "peak_cooling_w": round(max(row.cooling_w for row in intervals), 3),
        "peak_combined_w": round(max(row.heat_w + row.cooling_w for row in intervals), 3),
        "peak_temperature_c": round(max(temperatures), 3),
        "temperature_sd_c": round(pstdev(temperatures), 3),
        "sampled_seconds_above_target": DT_S * sum(row.temperature_c > TARGET_C for row in intervals),
        "degree_minutes_above_target": round(
            DT_S * sum(max(0.0, row.temperature_c - TARGET_C) for row in intervals) / 60, 3
        ),
        "samples_at_or_above_limit": sum(temp >= LIMIT_C for temp in temperatures),
        "step_response_s": response,
        "fallback_samples": sum(row.command_mode == "fallback" for row in intervals),
        "protective_samples": sum(row.command_mode == "protective" for row in intervals),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run paired cooling experiments")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for scenario in ("nominal", "telemetry_loss", "reduced_airflow"):
        for method in ("conventional", "predictive"):
            trace = run(scenario, method == "predictive")
            write_csv(args.output / f"{scenario}_{method}.csv", [asdict(row) for row in trace])
            summary.append({"scenario": scenario, "method": method, **metrics(trace)})
    write_csv(args.output / "summary.csv", summary)
    for result in summary:
        print(f"{result['scenario']:16} {result['method']:12} "
              f"{result['cooling_wh']:6.3f} Wh  {result['peak_temperature_c']:6.2f} °C")


if __name__ == "__main__":
    main()
