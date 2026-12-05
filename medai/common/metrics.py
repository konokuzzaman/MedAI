"""Discrimination and calibration metrics with patient-level bootstrap CIs."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    """Binary ECE with equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def binary_metrics(y_true, y_prob) -> dict[str, float]:
    """AUROC, AUPRC, ECE, Brier score and prevalence for one condition."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    out = {
        "n": int(len(y_true)),
        "prevalence": float(y_true.mean()),
        "ece": expected_calibration_error(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    return out


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true,
    y_prob,
    groups=None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and (1 - alpha) CI, resampling whole patients if ``groups`` is given."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y_true))
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}

    stats = []
    for _ in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([rows_by_group[g] for g in picked])
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric(y_true[idx], y_prob[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, y_prob)), float(lo), float(hi)


def top_k_accuracy(y_true_idx, prob_matrix, k: int = 3) -> float:
    """Share of cases whose true class is among the k highest-probability classes."""
    top = np.argsort(-np.asarray(prob_matrix), axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(np.asarray(y_true_idx), top)]))
