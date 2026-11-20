"""A2 MLP residual (engine "a2_mlp"): numpy-only forward pass of the shipped ensemble.

mlp.npz (written by training.a2.mlp) holds, for an ensemble of E members with L layers:
W0..W{L-1} (E, in, out) and b0..b{L-1} (E, 1, out) float32 weights, the target scaling mu / sd,
the input constants ld0 = ln 2.5 / ld1 = ln 21.5 and the tau axis (key tau_axis). The forward
pass runs in float64: SiLU between layers, linear output, mean over the members, then
r = out * sd + mu. Inputs are the training transform (training.a2.mlp.mlp_inputs):

    HA/30, (N_eq-1)/7, (ln d - ld0)/(ld1 - ld0), tau_meas/8, R, (tau_meas/R)/8

The engine adds tau_meas / R and calls a1.assemble_curve. Pure numpy (also runs in Pyodide).
"""
from __future__ import annotations

import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x), written with tanh so that large |x| does not overflow."""
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


class MlpResidual:
    def __init__(self, W: list[np.ndarray], b: list[np.ndarray], mu: float, sd: float, ld0: float, ld1: float,
                 tau_axis: np.ndarray):
        if not W or len(W) != len(b):
            raise ValueError("mlp weights: need the same number (>= 1) of W and b arrays")
        self.W = [np.asarray(w, dtype=np.float64) for w in W]
        self.b = [np.asarray(v, dtype=np.float64) for v in b]
        E = self.W[0].shape[0]
        for i, (w, v) in enumerate(zip(self.W, self.b)):
            if w.ndim != 3 or w.shape[0] != E or v.shape != (E, 1, w.shape[2]):
                raise ValueError(f"mlp layer {i}: bad shapes W {w.shape}, b {v.shape}")
            if i and w.shape[1] != self.W[i - 1].shape[2]:
                raise ValueError(f"mlp layer {i}: input size {w.shape[1]} != previous output {self.W[i - 1].shape[2]}")
        if self.W[0].shape[1] != 6 or self.W[-1].shape[2] != 1:
            raise ValueError("mlp: expected 6 inputs and 1 output")
        self.mu, self.sd = float(mu), float(sd)
        self.ld0, self.ld1 = float(ld0), float(ld1)
        self.tau_axis = np.asarray(tau_axis, dtype=np.float64)
        self.n_members = E

    @classmethod
    def load(cls, path) -> "MlpResidual":
        with np.load(path) as z:
            n = int(z["n_layers"])
            return cls([z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)], float(z["mu"]),
                       float(z["sd"]), float(z["ld0"]), float(z["ld1"]), z["tau_axis"])

    def inputs(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        return np.column_stack([X[:, 0] / 30.0, (X[:, 1] - 1.0) / 7.0,
                                (np.log(X[:, 2]) - self.ld0) / (self.ld1 - self.ld0),
                                X[:, 3] / 8.0, R, X[:, 3] / R / 8.0])

    def predict(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Residual r (float64, shape (n,)); X columns (HA deg, N_eq, d um, tau_meas), R per row."""
        h = self.inputs(X, R)[None, :, :]  # (1, n, 6), broadcast over the members
        last = len(self.W) - 1
        for i, (w, v) in enumerate(zip(self.W, self.b)):
            h = np.matmul(h, w) + v  # (E, n, out)
            if i < last:
                h = _silu(h)
        return h[..., 0].mean(axis=0) * self.sd + self.mu

    def curve_resid(self, half_angle_deg: float, n_eq: float, diameter_um: float, R: float) -> np.ndarray:
        """r on tau_axis for one condition."""
        n = self.tau_axis.size
        X = np.column_stack([np.full(n, float(half_angle_deg)), np.full(n, float(n_eq)),
                             np.full(n, float(diameter_um)), self.tau_axis])
        return self.predict(X, np.full(n, float(R)))
