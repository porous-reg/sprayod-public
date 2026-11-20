"""Apply the model correction to a measured-OD stack and flag unreliable pixels.

Engines (model card key "engine"):
- "lut": v1 table of true OD (lut.npz key true_od).
- "a1_resid_nunes": Nunes R + residual table (lut.npz key resid_od), a1.assemble_curve.
- "a2_mlp": Nunes R + MLP residual on the card tau axis (mlp.npz, sprayod.mlp_runtime), a1.assemble_curve.
Flags, support and the trusted range are the same for every engine.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from . import a1
from .domain import FLAG_ABOVE_TRUSTED, FLAG_NAN, FLAG_OUT_OF_SUPPORT, SUPPORT_LOWER_TOL, Condition, Domain
from .lut import Lut
from .mlp_runtime import MlpResidual


@dataclass
class CorrectionResult:
    tau_true: np.ndarray
    flags: np.ndarray
    curve_od: np.ndarray
    curve_true: np.ndarray
    flag_fraction: float


ENGINE_LUT = "lut"
ENGINE_A1 = "a1_resid_nunes"
ENGINE_MLP = "a2_mlp"
_ENGINES = (ENGINE_LUT, ENGINE_A1, ENGINE_MLP)


class Corrector:
    def __init__(self, model_dir: Path | None = None):
        root = resources.files("sprayod.models") if model_dir is None else Path(model_dir)
        card_bytes = root.joinpath("model_card.json").read_bytes()
        card = json.loads(card_bytes.decode("utf-8"))
        self.card_sha256 = hashlib.sha256(card_bytes).hexdigest()  # the card holds the support used for flags
        self.engine: str = card.get("engine", ENGINE_LUT)
        if self.engine not in _ENGINES:
            raise ValueError(f"unknown model engine {self.engine!r}")
        self.lut: Lut | None = None
        self.mlp: MlpResidual | None = None
        if self.engine == ENGINE_MLP:
            self._load_mlp(root, card)
        else:
            lut_path = root.joinpath("lut.npz")
            self.model_sha256 = hashlib.sha256(lut_path.read_bytes()).hexdigest()
            key = "resid_od" if self.engine == ENGINE_A1 else "true_od"
            with resources.as_file(lut_path) as p:
                self.lut = Lut.load(p, key=key)
        self.domain = Domain.from_card(card)
        t = card.get("trusted_tau_meas_max")  # optional: trusted range ceiling (measured OD); source in trusted_range_source
        self.trusted_tau_meas_max: float | None = None if t is None else float(t)
        self._card = card
        self._card_checked = False

    def _load_mlp(self, root, card: dict) -> None:
        name = card.get("model_file", "mlp.npz")
        path = root.joinpath(name)
        if not path.is_file():
            raise FileNotFoundError(f"model card engine {ENGINE_MLP!r} needs the weights file {name!r}, "
                                    f"not found in {root}")
        data = path.read_bytes()
        self.model_sha256 = hashlib.sha256(data).hexdigest()
        want = card.get("model_sha256")
        if want is None:
            raise RuntimeError(f"model card engine {ENGINE_MLP!r} needs model_sha256 (sha256 of {name})")
        if want != self.model_sha256:
            raise RuntimeError(f"{name} sha256 {self.model_sha256} != model card model_sha256 {want}")
        with resources.as_file(path) as p:
            self.mlp = MlpResidual.load(p)
        axis = self.mlp.tau_axis
        spec = card.get("tau_axis")
        if (spec is None or int(spec["n"]) != axis.size or abs(axis[0] - float(spec["min"])) > 1e-9
                or abs(axis[-1] - float(spec["max"])) > 1e-9):
            raise RuntimeError(f"{name} tau_axis ({axis.size} points, {axis[0]}..{axis[-1]}) "
                               f"does not match model card tau_axis {spec!r}")
        if np.count_nonzero(axis == 0.0) != 1 or np.any(np.diff(axis) <= 0):
            raise RuntimeError(f"{name} tau_axis must be increasing with exactly one 0.0 node")

    def _ratio(self, cond: Condition) -> float:
        """Nunes R of the condition (validated, cached at module level in a1)."""
        if not self._card_checked:
            a1.check_card_matches_runtime(self._card)
            self._card_checked = True
        return a1.condition_ratio(cond.half_angle_deg, cond.n_eq, cond.diameter_um)

    def _curve(self, cond: Condition) -> tuple[np.ndarray, np.ndarray]:
        if self.engine == ENGINE_MLP:
            R = self._ratio(cond)
            axis = self.mlp.tau_axis
            resid = self.mlp.curve_resid(cond.half_angle_deg, cond.n_eq, cond.diameter_um, R)
            return axis, a1.assemble_curve(axis, resid, R)
        axis, values = self.lut.curve(cond)
        if self.engine == ENGINE_A1:
            values = a1.assemble_curve(axis, values, self._ratio(cond))
        return axis, values

    def correct(self, tau_meas, cond: Condition, chunk_frames: int = 16,
                progress: Callable[[float], None] | None = None) -> CorrectionResult:
        self.domain.check(cond)
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        tau = np.asarray(tau_meas)
        if tau.ndim == 0:
            tau = tau.reshape(1)
        lo, hi = self.domain.support(cond)
        axis, curve = self._curve(cond)
        out = np.empty(tau.shape, dtype=np.float32)
        flags = np.zeros(tau.shape, dtype=np.uint8)
        n_flagged = 0
        for s in range(0, tau.shape[0], chunk_frames):
            x = tau[s : s + chunk_frames]
            nan = np.isnan(x)
            f = flags[s : s + chunk_frames]
            f[nan] |= FLAG_NAN
            f[(x < lo - SUPPORT_LOWER_TOL) | (x > hi)] |= FLAG_OUT_OF_SUPPORT  # NaN compares False
            if self.trusted_tau_meas_max is not None:
                f[x > self.trusted_tau_meas_max] |= FLAG_ABOVE_TRUSTED  # NaN compares False
            out[s : s + chunk_frames] = np.interp(x, axis, curve)  # NaN in -> NaN out
            n_flagged += int(np.count_nonzero(f))
            if progress is not None:
                progress(min(s + chunk_frames, tau.shape[0]) / tau.shape[0])
        frac = n_flagged / tau.size if tau.size else 0.0
        return CorrectionResult(out, flags, axis, curve, frac)
