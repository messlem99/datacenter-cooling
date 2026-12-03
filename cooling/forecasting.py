"""Train and assess direct multi-horizon workload prediction."""

from pathlib import Path

import numpy as np


LOOKBACK = 12
HORIZON = 24
DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def read_workload(path=DATASETS / "azure_chat_5s.csv"):
    return np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]


def features(history):
    return np.r_[
        1.0,
        history[-6:],
        np.mean(history[-3:]),
        np.mean(history[-12:]),
        np.std(history[-12:]),
        history[-1] - history[-2],
    ]


class WorkloadModel:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, power):
        x, y = [], []
        for rack in power.T:
            for origin in range(LOOKBACK - 1, len(rack) - HORIZON):
                x.append(features(rack[origin - LOOKBACK + 1 : origin + 1]))
                y.append(rack[origin + 1 : origin + HORIZON + 1])
        x, y = np.asarray(x), np.asarray(y)
        self.center = np.r_[0.0, x[:, 1:].mean(axis=0)]
        self.scale = np.r_[1.0, np.maximum(x[:, 1:].std(axis=0), 1e-8)]
        x = (x - self.center) / self.scale
        regularizer = np.eye(x.shape[1]) * self.alpha
        regularizer[0, 0] = 0.0
        self.weights = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
        return self

    def forecast(self, history):
        future = ((features(history) - self.center) / self.scale) @ self.weights
        return np.clip(future, 0, 55)


def predict(history, method, model):
    if method == "ridge":
        return model.forecast(history)
    if method == "persistence":
        return np.repeat(history[-1], HORIZON)
    trend = history[-1] - history[-2]
    return np.clip(history[-1] + trend * np.minimum(np.arange(1, HORIZON + 1), 4), 0, 55)


def evaluate(power, start, end, method, model):
    errors = []
    for rack in power.T:
        for i in range(max(start - 1, LOOKBACK - 1), end - HORIZON):
            history = rack[i - LOOKBACK + 1 : i + 1]
            errors.append(predict(history, method, model) - rack[i + 1 : i + HORIZON + 1])
    error = np.asarray(errors)
    return {
        "origins": len(errors),
        "mae_5s": round(float(np.abs(error[:, 0]).mean()), 6),
        "mae_30s": round(float(np.abs(error[:, 5]).mean()), 6),
        "mae_120s": round(float(np.abs(error[:, -1]).mean()), 6),
        "mae_all": round(float(np.abs(error).mean()), 6),
    }


def workload_scale(tokens):
    return np.maximum(1, np.quantile(tokens, 0.95, axis=0))


def scale_workload(tokens, scale):
    return 12 + 40 * np.minimum(tokens / scale, 1)


def fit_workload(tokens, *, scale_multiplier=1.0):
    train_end, validation_end = 3 * len(tokens) // 5, 4 * len(tokens) // 5
    scale = scale_multiplier * workload_scale(tokens[:train_end])
    power = scale_workload(tokens, scale)
    candidates = [WorkloadModel(alpha).fit(power[:train_end]) for alpha in (1, 10, 100, 1000)]
    model = min(
        candidates,
        key=lambda fit: evaluate(power, train_end, validation_end, "ridge", fit)["mae_all"],
    )
    scores = [
        {"method": method, **evaluate(power, validation_end, len(power), method, model)}
        for method in ("persistence", "trend", "ridge")
    ]
    return power, train_end, validation_end, model, scores
