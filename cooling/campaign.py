"""Run forecast, identification, fleet, and virtual commissioning experiments."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from .commissioning import simulate
from .forecasting import fit_workload, read_workload
from .identification import identify
from .rack_control import PIDGains
from .simulation import write_csv
from .twin import CHILLER_MAX_W, RACKS


TARGETS_C = (34.0, 35.5, 37.0, 38.5, 40.0)
PID_GRID = (PIDGains(0.07, 0.0009, 0.35), PIDGains(), PIDGains(0.15, 0.0018, 0.75))
POLICIES = ("pid", "mpc_persistence", "mpc_trend", "mpc_ridge")
MATCH_PEAK_C = 0.4
MATCH_EXPOSURE_C_MIN_PER_HOUR = 6.0
TARIFF_PER_KWH = 0.12
ELIGIBLE_PEAK_C = 38.0


def without_timing(result):
    return {
        key: value
        for key, value in result.items()
        if key not in ("worst_cycle_ms", "deadline_misses")
    }


def qualify(result):
    return result["limit_samples"] == 0 and result["peak_c"] <= ELIGIBLE_PEAK_C


def thermal_match(left, right, hours):
    return (
        left["limit_samples"] == right["limit_samples"] == 0
        and left.get("unserved_workload_wh", 0) == right.get("unserved_workload_wh", 0) == 0
        and abs(left["peak_c"] - right["peak_c"]) <= MATCH_PEAK_C
        and abs(left["exposure_c_min"] - right["exposure_c_min"]) / hours
        <= MATCH_EXPOSURE_C_MIN_PER_HOUR
    )


def development(load, model):
    rows = []
    for policy in (*POLICIES[:2], "mpc_ridge"):
        for target in TARGETS_C:
            for index, gains in enumerate(PID_GRID if policy == "pid" else (PIDGains(),)):
                result, _ = simulate(load, policy, target, model, gains=gains)
                rows.append(
                    dict(policy=policy, target_c=target, gain_index=index, **without_timing(result))
                )
    winners = {}
    for policy in ("pid", "mpc_ridge"):
        feasible = [row for row in rows if row["policy"] == policy and qualify(row)]
        winners[policy] = min(feasible, key=lambda row: row["cooling_wh"])
    hours = len(load) * 5 / 3600
    if not thermal_match(winners["pid"], winners["mpc_ridge"], hours):
        pid = [row for row in rows if row["policy"] == "pid"]
        mpc = [row for row in rows if row["policy"] == "mpc_ridge"]
        pair = min(
            ((a, b) for a in pid for b in mpc if thermal_match(a, b, hours)),
            key=lambda pair: sum(row["cooling_wh"] for row in pair),
        )
        winners = dict(zip(("pid", "mpc_ridge"), pair, strict=True))
    return rows, winners


def report(output, hours=2.0, pace=0.05):
    output.mkdir(parents=True, exist_ok=True)
    power, train_end, dev_end, model, scores = fit_workload(read_workload())
    write_csv(output / "forecast.csv", scores)
    data, split, _, estimate, identification = identify()
    write_csv(
        output / "identification.csv",
        [
            dict(
                time_s=int(record[0]),
                measured_t1_c=round(float(record[3]), 4),
                measured_t2_c=round(float(record[4]), 4),
                fitted_t1_c=round(float(fit[0]), 4),
                fitted_t2_c=round(float(fit[1]), 4),
            )
            for record, fit in zip(data[split:], estimate, strict=True)
        ],
    )
    grid, winners = development(power[train_end:dev_end], model)
    write_csv(output / "development.csv", grid)
    test_power = power[dev_end:]
    table = []
    for policy in POLICIES:
        source = winners["pid" if policy == "pid" else "mpc_ridge"]
        target = source["target_c"]
        gains = PID_GRID[source["gain_index"]] if policy == "pid" else PIDGains()
        stats, _ = simulate(test_power, policy, target, model, gains=gains)
        table.append(dict(policy=policy, target_c=target, **without_timing(stats)))
    write_csv(output / "control.csv", table)

    benchmark = []
    length = max(1, round(hours * 3600 / 5))
    period = test_power[np.arange(length) % len(test_power)]
    for policy in ("pid", "mpc_ridge"):
        selection = winners[policy]
        gains = PID_GRID[selection["gain_index"]] if policy == "pid" else PIDGains()
        stats, _ = simulate(period, policy, selection["target_c"], model, gains=gains)
        yearly = stats["cooling_wh"] / 1000 / (length * 5 / 3600) * 8760
        benchmark.append(
            dict(
                policy=policy,
                modeled_hours=length * 5 / 3600,
                annual_cooling_kwh=round(yearly, 2),
                annual_cost_at_012_per_kwh=round(yearly * TARIFF_PER_KWH, 2),
                **without_timing(stats)
            )
        )
    write_csv(output / "economics.csv", benchmark)

    selected = winners["mpc_ridge"]["target_c"]
    fault_stats, events = simulate(
        test_power[:80], "mpc_ridge", selected, model, network=True, faults=True, pace=pace
    )
    write_csv(output / "commissioning.csv", events)
    three_zones = tuple(
        replace(spec, recirculation=spec.recirculation + offset)
        for offset in (0.0, 0.03, 0.06)
        for spec in RACKS
    )
    fleet_load = np.column_stack(
        (test_power, np.roll(test_power, 7, axis=0), np.roll(test_power, 13, axis=0))
    )
    fleet, _ = simulate(fleet_load, "mpc_ridge", selected, model, racks=three_zones)
    provisioned, _ = simulate(
        fleet_load, "mpc_ridge", selected, model, racks=three_zones, coil_max_w=3 * CHILLER_MAX_W
    )
    results = {
        "training_intervals": train_end,
        "validation_intervals": dev_end - train_end,
        "test_intervals": len(test_power),
        "ridge_alpha": model.alpha,
        "identification": identification,
        "selected_pid_gains": asdict(PID_GRID[winners["pid"]["gain_index"]]),
        "heldout_match": thermal_match(table[0], table[-1], len(test_power) * 5 / 3600),
        "extended_match": thermal_match(*benchmark, length * 5 / 3600),
        "heldout_development_peak_goal_met": all(qualify(row) for row in (table[0], table[-1])),
        "commissioning": without_timing(fault_stats),
        "commissioning_watchdog_intervals": len(
            {row["time_s"] for row in events if row["watchdog"]}
        ),
        "commissioning_scheduler_period_s": pace,
        "commissioning_deadline_misses": fault_stats["deadline_misses"],
        "commissioning_cycle_max_ms": fault_stats["worst_cycle_ms"],
        "nine_rack_fixed_cooling_capacity": without_timing(fleet),
        "nine_rack_scaled_cooling_capacity": without_timing(provisioned),
    }
    (output / "run.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/digital-twin"))
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--pace", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.hours <= 24 or not 0 <= args.pace <= 5:
        parser.error("hours must be in (0,24] and pace in [0,5]")
    report(args.output, args.hours, args.pace)


if __name__ == "__main__":
    main()
