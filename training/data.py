"""Dataset loading and condition-level splits (V1 validation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

DATA_CSV = Path(
    r"B:\FTP\DJSHS\outputs\multi_scattering_actual_20260913\actual_multi_scattering_5col.csv"
)
FEATURES = ["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um", "measured_od"]
TARGET = "true_od"
SEED = 20260913
_CONDITION = FEATURES[:3]
_ANGLE = "diffuser_half_angle_deg"


def load_dataset(path: Path = DATA_CSV, max_half_angle: float = 30.0) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df[_ANGLE] <= max_half_angle].reset_index(drop=True)


def _condition_ids(df: pd.DataFrame) -> np.ndarray:
    """Integer id per row identifying its (angle, f_stop, diameter) condition."""
    return df.groupby(_CONDITION, sort=True).ngroup().to_numpy()


def split_conditions(
    df: pd.DataFrame, test_fraction: float = 0.2, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by whole conditions, stratified by diffuser half-angle."""
    conditions = df[_CONDITION].drop_duplicates().reset_index(drop=True)
    train_c, test_c = train_test_split(
        conditions, test_size=test_fraction, stratify=conditions[_ANGLE], random_state=seed
    )
    test_keys = set(map(tuple, test_c.to_numpy()))
    is_test = np.fromiter(
        (tuple(r) in test_keys for r in df[_CONDITION].to_numpy()), dtype=bool, count=len(df)
    )
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def cv_folds(
    train: pd.DataFrame, n_splits: int = 5, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Condition-grouped, angle-stratified CV folds as positional index arrays."""
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = _condition_ids(train)
    return [
        (tr, va) for tr, va in skf.split(train, train[_ANGLE].to_numpy(), groups)
    ]
