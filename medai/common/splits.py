"""Patient-level data splits: no patient appears in more than one split."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def patient_level_split(
    df: pd.DataFrame,
    patient_col: str | None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test by patient.

    If ``patient_col`` is None, each row is treated as its own patient
    (only correct when the data has one row per person, e.g. BRFSS).
    """
    groups = df[patient_col].to_numpy() if patient_col else np.arange(len(df))

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, groups=groups))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]

    rel_val = val_size / (1.0 - test_size)
    inner = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    train_idx, val_idx = next(inner.split(rest, groups=groups[rest_idx]))
    return rest.iloc[train_idx], rest.iloc[val_idx], test


def assert_no_patient_overlap(*splits: pd.DataFrame, patient_col: str) -> None:
    """Raise if any patient appears in two splits."""
    seen: set = set()
    for i, part in enumerate(splits):
        ids = set(part[patient_col].unique())
        overlap = seen & ids
        if overlap:
            raise ValueError(f"split {i} shares {len(overlap)} patients with an earlier split")
        seen |= ids
