"""V1 symptom expert: predicts a ranked list of 49 conditions from DDXPlus symptoms and history.

Usage:
    python -m medai.experts.symptoms.train_ddxplus --data-dir data/ddxplus

Baseline: multi-hot evidence features + age/sex, multinomial logistic regression.
DDXPlus patients are synthetic, so results show the method, not real-world accuracy.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from medai.common.metrics import top_k_accuracy

SPLITS = {
    "train": "release_train_patients",
    "val": "release_validate_patients",
    "test": "release_test_patients",
}


def read_split(data_dir: Path, name: str, nrows: int | None) -> pd.DataFrame:
    for ext in (".csv", ".zip", ""):
        path = data_dir / f"{name}{ext}"
        if path.exists():
            return pd.read_csv(path, nrows=nrows)
    raise SystemExit(f"Missing {name}.csv in {data_dir}. See data/README.md.")


def evidence_tokens(cell: str) -> list[str]:
    """'E_53_@_V_44' style tokens are kept whole, so each answer value is its own feature."""
    return list(ast.literal_eval(cell)) if isinstance(cell, str) else []


def featurize(df: pd.DataFrame, mlb: MultiLabelBinarizer, fit: bool = False):
    tokens = df["EVIDENCES"].map(evidence_tokens)
    ev = mlb.fit_transform(tokens) if fit else mlb.transform(tokens)
    age = (df["AGE"].clip(0, 110).to_numpy() / 110.0).reshape(-1, 1)
    sex = (df["SEX"].astype(str).str.upper().str.startswith("M")).astype(float).to_numpy().reshape(-1, 1)
    return sparse.hstack([sparse.csr_matrix(ev), sparse.csr_matrix(age), sparse.csr_matrix(sex)]).tocsr()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/ddxplus"))
    ap.add_argument("--out", type=Path, default=Path("outputs/symptoms_ddxplus"))
    ap.add_argument("--nrows", type=int, default=200_000, help="training rows to use (full set is ~1M)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train = read_split(args.data_dir, SPLITS["train"], args.nrows)
    val = read_split(args.data_dir, SPLITS["val"], None)
    test = read_split(args.data_dir, SPLITS["test"], None)
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")

    mlb = MultiLabelBinarizer(sparse_output=False)
    X_tr = featurize(train, mlb, fit=True)
    X_va, X_te = featurize(val, mlb), featurize(test, mlb)

    enc = LabelEncoder().fit(pd.concat([train, val, test])["PATHOLOGY"])
    y_tr, y_va, y_te = (enc.transform(d["PATHOLOGY"]) for d in (train, val, test))

    model = LogisticRegression(max_iter=300, C=1.0, random_state=args.seed)
    model.fit(X_tr, y_tr)

    report = {}
    for name, X, y in (("val", X_va, y_va), ("test", X_te, y_te)):
        proba = np.zeros((X.shape[0], len(enc.classes_)))
        proba[:, model.classes_] = model.predict_proba(X)
        report[name] = {f"top{k}_accuracy": top_k_accuracy(y, proba, k) for k in (1, 3, 5)}
        print(name, {k: round(v, 4) for k, v in report[name].items()})

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "mlb": mlb, "labels": enc}, args.out / "model.joblib")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
