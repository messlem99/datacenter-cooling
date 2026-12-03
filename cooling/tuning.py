"""Compare thermal exposure and energy across MPC objective weights."""

import argparse
from dataclasses import replace
from pathlib import Path

from .mpc import Tuning
from .simulation import metrics, run, write_csv


SCENARIOS = ("nominal", "telemetry_loss", "reduced_airflow")
ENERGY_WEIGHTS = (0.25, 0.70, 1.0, 1.5, 2.0)
TRACKING_TARGETS_C = (37.0, 37.25, 37.75)


def sweep():
    for target in TRACKING_TARGETS_C:
        for weight in ENERGY_WEIGHTS:
            tuning = replace(Tuning(), energy_weight=weight, tracking_target_c=target)
            for scenario in SCENARIOS:
                yield {
                    "scenario": scenario,
                    "energy_weight": weight,
                    "tracking_target_c": target,
                    **metrics(run(scenario, True, tuning=tuning)),
                }


def main():
    parser = argparse.ArgumentParser(description="Compare MPC tuning tradeoffs")
    parser.add_argument("--output", type=Path, default=Path("results/tuning.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, list(sweep()))


if __name__ == "__main__":
    main()
