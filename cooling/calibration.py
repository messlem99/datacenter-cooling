"""Linear sensor calibration from paired reference observations."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Calibration:
    gain: float
    offset: float
    rmse: float

    def apply(self, reading):
        return self.gain * reading + self.offset


def fit_linear(observations):
    points = tuple(observations)
    if len(points) < 2 or not all(isfinite(x) and isfinite(y) for x, y in points):
        raise ValueError("Provide at least two finite reference pairs")
    readings, references = zip(*points)
    x_mean, y_mean = mean(readings), mean(references)
    spread = sum((x - x_mean) ** 2 for x in readings)
    if spread == 0:
        raise ValueError("Calibration readings must span a nonzero range")
    gain = sum((x - x_mean) * (y - y_mean) for x, y in points) / spread
    offset = y_mean - gain * x_mean
    rmse = mean((gain * x + offset - y) ** 2 for x, y in points) ** 0.5
    return Calibration(gain, offset, rmse)
