import numpy as np
import pandas as pd
import pytest

from medai.common.calibration import PatternTemperatureScaler, TemperatureScaler
from medai.common.metrics import binary_metrics, bootstrap_ci, expected_calibration_error, top_k_accuracy
from medai.common.splits import assert_no_patient_overlap, patient_level_split
from sklearn.metrics import roc_auc_score


def test_patient_level_split_has_no_overlap():
    df = pd.DataFrame({"pid": np.repeat(np.arange(200), 3), "x": np.arange(600)})
    tr, va, te = patient_level_split(df, "pid", seed=1)
    assert len(tr) + len(va) + len(te) == len(df)
    assert_no_patient_overlap(tr, va, te, patient_col="pid")


def test_overlap_is_detected():
    a = pd.DataFrame({"pid": [1, 2]})
    b = pd.DataFrame({"pid": [2, 3]})
    with pytest.raises(ValueError):
        assert_no_patient_overlap(a, b, patient_col="pid")


def test_ece_is_zero_for_perfect_calibration():
    y = np.array([0, 1] * 500)
    p = np.full(1000, 0.5)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_temperature_scaling_reduces_ece_on_overconfident_model():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.95, 20000)
    y = rng.binomial(1, true_p)
    logit = np.log(true_p / (1 - true_p))
    overconfident = 1 / (1 + np.exp(-3 * logit))
    scaler = TemperatureScaler().fit(y[:10000], overconfident[:10000])
    assert scaler.temperature == pytest.approx(3.0, rel=0.15)
    before = expected_calibration_error(y[10000:], overconfident[10000:])
    after = expected_calibration_error(y[10000:], scaler.transform(overconfident[10000:]))
    assert after < before / 3


def test_pattern_scaler_learns_separate_temperatures():
    rng = np.random.default_rng(1)
    n = 8000
    pattern = np.where(np.arange(n) % 2 == 0, "labs", "labs+cxr")
    true_p = rng.uniform(0.05, 0.95, n)
    y = rng.binomial(1, true_p)
    z = np.log(true_p / (1 - true_p))
    sharp = np.where(pattern == "labs", 1.0, 2.5)
    pred = 1 / (1 + np.exp(-sharp * z))
    s = PatternTemperatureScaler().fit(y, pred, pattern)
    assert s.scalers["labs"].temperature == pytest.approx(1.0, rel=0.15)
    assert s.scalers["labs+cxr"].temperature == pytest.approx(2.5, rel=0.15)


def test_metrics_and_bootstrap():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.3, 2000)
    p = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.15, 2000), 0, 1)
    m = binary_metrics(y, p)
    assert 0.5 < m["auroc"] <= 1
    est, lo, hi = bootstrap_ci(roc_auc_score, y, p, groups=np.arange(2000) // 2, n_boot=100)
    assert lo <= est <= hi


def test_top_k_accuracy():
    probs = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    assert top_k_accuracy([2, 1], probs, k=1) == 0.0
    assert top_k_accuracy([2, 1], probs, k=2) == 1.0
