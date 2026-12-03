import argparse
from pathlib import Path

from .controller import LIMIT_C
from .simulation import (
    AMBIENT_AMPLITUDE_C, LOAD_PROFILE, NOMINAL_AMBIENT_C, metrics, run, write_csv,
)


AMBIENT_OFFSETS_C = (0, 2, 4, 6, 8)
AIRFLOW_FRACTIONS = (1.0, 0.9, 0.8, 0.7, 0.6)
PEAK_LOAD_W = max(heat for _, heat in LOAD_PROFILE)


def sweep():
    for airflow in AIRFLOW_FRACTIONS:
        for offset in AMBIENT_OFFSETS_C:
            max_ambient = NOMINAL_AMBIENT_C + offset + AMBIENT_AMPLITUDE_C
            full_duty_equilibrium = max_ambient + PEAK_LOAD_W / (0.55 + 3.0 * airflow)
            for predictive in (False, True):
                trace = run(
                    "nominal", predictive, ambient_offset_c=offset, airflow_fraction=airflow
                )
                peak = max(row.temperature_c for row in trace)
                yield {
                    "airflow_fraction": airflow,
                    "ambient_offset_c": offset,
                    "method": "predictive" if predictive else "conventional",
                    "thermal_margin_c": round(LIMIT_C - peak, 3),
                    "full_duty_steady_margin_c": round(LIMIT_C - full_duty_equilibrium, 3),
                    **metrics(trace),
                }


def main():
    parser = argparse.ArgumentParser(description="Run the ambient and airflow experiment")
    parser.add_argument("--output", type=Path, default=Path("results/envelope.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, list(sweep()))


if __name__ == "__main__":
    main()
