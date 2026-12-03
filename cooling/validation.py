"""Evaluate arrival-only workload transfer and two-record thermal identification."""

import argparse
import csv
import json
from pathlib import Path
from itertools import groupby

import numpy as np

from .campaign import PID_GRID, development, thermal_match, without_timing
from .commissioning import simulate
from .forecasting import DATASETS, evaluate, fit_workload, scale_workload, workload_scale
from .identification import identify
from .simulation import write_csv


def arrival_windows(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        next(rows)
        return {
            window: np.asarray([row[2:] for row in samples], dtype=float)
            for window, samples in groupby(rows, key=lambda row: row[0])
        }


def replay_validation(windows, scale_multiplier):
    primary = next(iter(windows))
    power, train_end, dev_end, model, _ = fit_workload(
        windows[primary], scale_multiplier=scale_multiplier
    )
    scale = scale_multiplier * workload_scale(windows[primary][:train_end])
    _, selected = development(power[train_end:dev_end], model)
    frozen = {"pid": selected["pid"]["target_c"], "mpc_ridge": selected["mpc_ridge"]["target_c"]}
    pid_gains = PID_GRID[selected["pid"]["gain_index"]]
    forecast_rows, control_rows, matches = [], [], {}
    for name, tokens in windows.items():
        boundary = dev_end if name == primary else 0
        samples = power if name == primary else scale_workload(tokens, scale)
        saturation = round(float(np.mean(tokens[boundary:] >= scale)), 6)
        for method in ("persistence", "trend", "ridge"):
            scores = evaluate(samples, boundary, len(samples), method, model)
            forecast_rows.append(
                dict(
                    scale_multiplier=scale_multiplier,
                    window_start=name,
                    capped_fraction=saturation,
                    method=method,
                    **scores
                )
            )
        paired = []
        hours = (len(samples) - boundary) * 5 / 3600
        for method, target in frozen.items():
            stats, _ = simulate(samples[boundary:], method, target, model, gains=pid_gains)
            paired.append(stats)
            control_rows.append(
                dict(
                    scale_multiplier=scale_multiplier,
                    window_start=name,
                    duration_hours=hours,
                    policy=method,
                    target_c=target,
                    **without_timing(stats)
                )
            )
        matches[name] = thermal_match(*paired, hours)
    return (
        forecast_rows,
        control_rows,
        {
            "scale_multiplier": scale_multiplier,
            "ridge_alpha": model.alpha,
            "tokens_at_capacity": scale.tolist(),
            "heldout_energy_comparison_qualified": matches,
        },
    )


def validate(output):
    windows = arrival_windows(DATASETS / "azure_input_5s.csv")
    forecast_rows, control_rows, assumptions = [], [], []
    for multiplier in (1.0, 2.0):
        forecast, control, calibration = replay_validation(windows, multiplier)
        forecast_rows.extend(forecast)
        control_rows.extend(control)
        assumptions.append(calibration)

    *_, baseline = identify()
    data, split, _, prediction, joint = identify(auxiliary=DATASETS / "tclab_random_steps.csv")
    write_csv(output / "arrival_forecast.csv", forecast_rows)
    write_csv(output / "arrival_control.csv", control_rows)
    write_csv(
        output / "joint_thermal_holdout.csv",
        [
            dict(
                time_s=int(row[0]),
                measured_t1_c=round(float(row[3]), 4),
                measured_t2_c=round(float(row[4]), 4),
                predicted_t1_c=round(float(forecast[0]), 4),
                predicted_t2_c=round(float(forecast[1]), 4),
            )
            for row, forecast in zip(data[split:], prediction, strict=True)
        ],
    )
    record = {
        "arrival_only_power_assumptions": assumptions,
        "lab_single_record": baseline,
        "lab_joint_fit": joint,
    }
    (output / "validation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/digital-twin"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    validate(args.output)


if __name__ == "__main__":
    main()
