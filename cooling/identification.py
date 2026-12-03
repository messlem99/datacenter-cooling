"""Identify a coupled two-node thermal model from a public heater experiment."""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from .forecasting import DATASETS


def response(data, parameters, equilibrium):
    loss1, loss2, c1, c2, gain1, gain2 = parameters
    dynamics = np.array([[-loss1 - c1, c1], [c2, -loss2 - c2]])
    gain = np.diag([gain1, gain2])
    transition = expm(dynamics)
    forcing = np.linalg.solve(dynamics, transition - np.eye(2))
    offset = -dynamics @ equilibrium
    states = np.empty((len(data), 2))
    states[0] = data[0, 3:5]
    for i, duty in enumerate(data[:-1, 1:3] / 100):
        states[i + 1] = transition @ states[i] + forcing @ (offset + gain @ duty)
    return states


def resample(path):
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    time = np.arange(0, int(raw[-1, 0]) + 1)
    held = np.searchsorted(raw[:, 0], time, side="right") - 1
    return np.column_stack(
        (time, raw[held, 1:3], *[np.interp(time, raw[:, 0], raw[:, col]) for col in (3, 4)])
    )


def identify(path=DATASETS / "tclab_two_heater.csv", auxiliary=None):
    data = resample(path)
    split = 420
    equilibrium = data[:10, 3:5].mean(axis=0)
    experiments = [(data[:split], equilibrium)]
    if auxiliary is not None:
        excited = resample(auxiliary)
        experiments.append((excited, excited[0, 3:5]))

    def residual(parameters):
        return np.concatenate(
            [
                (response(samples, parameters, initial) - samples[:, 3:5]).ravel()
                / np.sqrt(len(samples))
                for samples, initial in experiments
            ]
        )

    fit = least_squares(
        residual,
        x0=(0.012, 0.012, 0.004, 0.004, 0.6, 0.35),
        bounds=((0.001, 0.001, 0, 0, 0, 0), (0.08, 0.08, 0.06, 0.06, 2, 2)),
    )
    holdout = data[split:]
    estimated = response(holdout, fit.x, equilibrium)
    residual = estimated - holdout[:, 3:5]
    return (
        data,
        split,
        fit.x,
        estimated,
        {
            "fit_samples": sum(len(samples) for samples, _ in experiments),
            "holdout_samples": len(holdout),
            "holdout_mae_t1_c": round(float(np.abs(residual[:, 0]).mean()), 4),
            "holdout_mae_t2_c": round(float(np.abs(residual[:, 1]).mean()), 4),
            "maximum_underprediction_c": round(float(-residual.min()), 4),
            "converged": bool(fit.success),
            "parameters": dict(
                zip(
                    (
                        "loss_1_per_s",
                        "loss_2_per_s",
                        "coupling_1_per_s",
                        "coupling_2_per_s",
                        "gain_1_c_per_s",
                        "gain_2_c_per_s",
                    ),
                    map(float, fit.x),
                    strict=True,
                )
            ),
        },
    )
