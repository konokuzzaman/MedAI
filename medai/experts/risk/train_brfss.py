"""V1 risk-factor expert: one calibrated XGBoost model per chronic condition, trained on BRFSS.

Usage:
    python -m medai.experts.risk.train_brfss --data data/brfss/LLCP2023.XPT

Notes:
- BRFSS is a weighted survey. This baseline ignores survey weights, so its
  numbers describe the sample, not the US population.
- Labels are self-reported diagnoses, not clinical records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from xgboost import XGBClassifier

from medai.common.calibration import TemperatureScaler
from medai.common.metrics import binary_metrics, bootstrap_ci
from medai.common.splits import patient_level_split
from sklearn.metrics import roc_auc_score


def load_brfss(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, nrows=nrows)
    df = pd.read_sas(path, format="xport", encoding="latin-1")
    return df.head(nrows) if nrows else df


def prepare_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = {}
    for name, kind in cfg["features"].items():
        if name not in df.columns:
            print(f"  warning: feature {name} not in file, skipped (check codebook)")
            continue
        col = pd.to_numeric(df[name], errors="coerce")
        if kind == "categorical":
            col = col.where(~col.isin(cfg["missing_codes"]))
        cols[name] = col
    if not cols:
        raise SystemExit("No configured features found. Update configs/brfss.yaml for your BRFSS year.")
    return pd.DataFrame(cols, index=df.index)


def train_one(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[dict, XGBClassifier, TemperatureScaler]:
    data = X.assign(_y=y.to_numpy())
    train, val, test = patient_level_split(data, patient_col=None, seed=seed)

    model = XGBClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
    )
    feats = list(X.columns)
    model.fit(train[feats], train["_y"], eval_set=[(val[feats], val["_y"])], verbose=False)

    scaler = TemperatureScaler().fit(val["_y"], model.predict_proba(val[feats])[:, 1])
    p_raw = model.predict_proba(test[feats])[:, 1]
    p_cal = scaler.transform(p_raw)

    report = {
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "temperature": scaler.temperature,
        "test_uncalibrated": binary_metrics(test["_y"], p_raw),
        "test_calibrated": binary_metrics(test["_y"], p_cal),
    }
    est, lo, hi = bootstrap_ci(roc_auc_score, test["_y"].to_numpy(), p_cal, n_boot=200, seed=seed)
    report["test_auroc_95ci"] = [lo, hi]
    importance = dict(zip(feats, model.feature_importances_.round(4).tolist()))
    report["feature_importance"] = dict(sorted(importance.items(), key=lambda kv: -kv[1]))
    return report, model, scaler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="BRFSS .XPT or .csv file")
    ap.add_argument("--config", type=Path, default=Path("configs/brfss.yaml"))
    ap.add_argument("--out", type=Path, default=Path("outputs/risk_brfss"))
    ap.add_argument("--nrows", type=int, default=None, help="use only the first N rows (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    print(f"Loading {args.data} ...")
    df = load_brfss(args.data, args.nrows)
    print(f"  {len(df):,} rows, {df.shape[1]} columns")
    X_all = prepare_features(df, cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for target, spec in cfg["targets"].items():
        col = spec["column"]
        if col not in df.columns:
            print(f"skip {target}: column {col} not in file")
            continue
        raw = pd.to_numeric(df[col], errors="coerce")
        keep = raw.isin(spec["positive"] + spec["negative"])
        y = raw[keep].isin(spec["positive"]).astype(int)
        print(f"\n{target}: {keep.sum():,} rows, prevalence {y.mean():.3f}")

        report, model, scaler = train_one(X_all[keep], y, args.seed)
        cal = report["test_calibrated"]
        print(
            f"  AUROC {cal['auroc']:.3f} (95% CI {report['test_auroc_95ci'][0]:.3f}-{report['test_auroc_95ci'][1]:.3f})"
            f"  AUPRC {cal['auprc']:.3f}  ECE {cal['ece']:.4f}  Brier {cal['brier']:.4f}"
        )
        model.save_model(args.out / f"{target}.json")
        (args.out / f"{target}_temperature.json").write_text(json.dumps({"temperature": scaler.temperature}))
        summary[target] = report

    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved models and metrics to {args.out}")


if __name__ == "__main__":
    main()
