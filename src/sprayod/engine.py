"""Apply the LUT correction to a measured-OD stack and flag unreliable pixels."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .domain import FLAG_NAN, FLAG_OUT_OF_SUPPORT, SUPPORT_LOWER_TOL, Condition, Domain
from .lut import Lut


@dataclass
class CorrectionResult:
    tau_true: np.ndarray
    flags: np.ndarray
    curve_od: np.ndarray
    curve_true: np.ndarray
    flag_fraction: float


class Corrector:
    def __init__(self, model_dir: Path | None = None):
        root = resources.files("sprayod.models") if model_dir is None else Path(model_dir)
        lut_path = root.joinpath("lut.npz")
        card_bytes = root.joinpath("model_card.json").read_bytes()
        card = json.loads(card_bytes.decode("utf-8"))
        self.model_sha256 = hashlib.sha256(lut_path.read_bytes()).hexdigest()
        self.card_sha256 = hashlib.sha256(card_bytes).hexdigest()  # the card holds the support used for flags
        with resources.as_file(lut_path) as p:
            self.lut = Lut.load(p)
        self.domain = Domain.from_card(card)

    def correct(self, tau_meas, cond: Condition, chunk_frames: int = 16,
                progress: Callable[[float], None] | None = None) -> CorrectionResult:
        self.domain.check(cond)
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        tau = np.asarray(tau_meas)
        if tau.ndim == 0:
            tau = tau.reshape(1)
        lo, hi = self.domain.support(cond)
        axis, curve = self.lut.curve(cond)
        out = np.empty(tau.shape, dtype=np.float32)
        flags = np.zeros(tau.shape, dtype=np.uint8)
        n_flagged = 0
        for s in range(0, tau.shape[0], chunk_frames):
            x = tau[s : s + chunk_frames]
            nan = np.isnan(x)
            f = flags[s : s + chunk_frames]
            f[nan] |= FLAG_NAN
            f[(x < lo - SUPPORT_LOWER_TOL) | (x > hi)] |= FLAG_OUT_OF_SUPPORT  # NaN compares False
            out[s : s + chunk_frames] = np.interp(x, axis, curve)  # NaN in -> NaN out
            n_flagged += int(np.count_nonzero(f))
            if progress is not None:
                progress(min(s + chunk_frames, tau.shape[0]) / tau.shape[0])
        frac = n_flagged / tau.size if tau.size else 0.0
        return CorrectionResult(out, flags, axis, curve, frac)
