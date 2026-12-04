"""Engine gate (spec 2.2): ship direct LightGBM only if every criterion passes."""
from __future__ import annotations

from typing import Literal

ACCURACY_RATIO = 1.1  # LightGBM holdout RMSE and MAE <= 1.1 x hybrid
MAX_SECONDS_1E8 = 120.0  # direct predict of 1e8 pixels within 2 minutes
MAX_MODEL_MB = 20.0  # saved model.txt size


def gate_checks(results: dict) -> dict[str, bool]:
    h, lgb = results["hybrid"], results["lightgbm"]
    return {
        "rmse": lgb["rmse"] <= ACCURACY_RATIO * h["rmse"],
        "mae": lgb["mae"] <= ACCURACY_RATIO * h["mae"],
        "seconds_1e8": lgb["seconds_1e8"] <= MAX_SECONDS_1E8,
        "model_mb": lgb["model_mb"] <= MAX_MODEL_MB,
    }


def gate(results: dict) -> Literal["lightgbm", "lut"]:
    """Return "lightgbm" when all spec 2.2 criteria pass, else "lut".

    The no-PyTorch-at-runtime criterion holds by construction for LightGBM.
    Monotonicity is reported, not gated (spec 2.2: "위반 비율을 보고").
    """
    return "lightgbm" if all(gate_checks(results).values()) else "lut"
