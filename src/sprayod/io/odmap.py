"""Pre-computed optical-depth maps."""
from __future__ import annotations

from typing import Literal

import numpy as np


def load_odmap(arr: np.ndarray, base: Literal["e", "10"]) -> np.ndarray:
    """Return tau (float32) in natural-log units. base="10" (decadic OD) is multiplied by ln 10.

    ``base`` has no default: confusing the two is a 2.3x error.
    """
    if base == "e":
        k = 1.0
    elif base == "10":
        k = float(np.log(10.0))
    else:
        raise ValueError(f"base must be 'e' or '10', got {base!r}")
    return np.asarray(arr, dtype=np.float32) * np.float32(k)
