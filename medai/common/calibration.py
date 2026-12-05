"""Post-hoc calibration: temperature scaling, globally or per missing-input pattern."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class TemperatureScaler:
    """Fit one temperature T on validation data; calibrated p = sigmoid(logit / T)."""

    def __init__(self) -> None:
        self.temperature = 1.0

    def fit(self, y_true, y_prob) -> "TemperatureScaler":
        y = np.asarray(y_true, dtype=float)
        z = _logit(y_prob)

        def nll(log_t: float) -> float:
            p = np.clip(_sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform(self, y_prob):
        return _sigmoid(_logit(y_prob) / self.temperature)


class PatternTemperatureScaler:
    """One temperature per missing-input pattern (e.g. 'labs+ecg', 'labs+ecg+cxr').

    Patterns with fewer than ``min_count`` validation cases fall back to the
    global temperature.
    """

    def __init__(self, min_count: int = 50) -> None:
        self.min_count = min_count
        self.global_scaler = TemperatureScaler()
        self.scalers: dict[str, TemperatureScaler] = {}

    def fit(self, y_true, y_prob, patterns) -> "PatternTemperatureScaler":
        y_true, y_prob, patterns = map(np.asarray, (y_true, y_prob, patterns))
        self.global_scaler.fit(y_true, y_prob)
        for pat in np.unique(patterns):
            m = patterns == pat
            if m.sum() >= self.min_count and len(np.unique(y_true[m])) == 2:
                self.scalers[str(pat)] = TemperatureScaler().fit(y_true[m], y_prob[m])
        return self

    def transform(self, y_prob, patterns):
        y_prob, patterns = np.asarray(y_prob, dtype=float), np.asarray(patterns)
        out = self.global_scaler.transform(y_prob)
        for pat, scaler in self.scalers.items():
            m = patterns == pat
            out[m] = scaler.transform(y_prob[m])
        return out
