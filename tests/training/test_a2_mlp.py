"""training.a2.mlp: torch training / export vs the numpy runtime (A2 Task 11)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sprayod.mlp_runtime import MlpResidual  # noqa: E402
from training.a2 import mlp as M  # noqa: E402
from training.data import FEATURES, TARGET  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SHIPPED_NPZ = ROOT / "src" / "sprayod" / "models" / "mlp.npz"
TOL = 1e-5


def _inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 30, n), rng.uniform(1, 8, n), np.exp(rng.uniform(np.log(2.5), np.log(21.5), n)),
                         rng.uniform(-0.2, 8, n)])
    X[: n // 4, 3] = -0.2  # axis ends, explicitly
    X[n // 4: n // 2, 3] = 8.0
    X[:4, :3] = [[0, 1, 2.5], [30, 8, 21.5], [30, 1, 2.5], [0, 8, 21.5]]
    return X, rng.uniform(0.05, 1.0, n)


def _torch_resid(W, b, mu, sd, X, R):
    net = M.EnsMLP.from_arrays(W, b)
    with torch.no_grad():
        out = net(torch.from_numpy(M.mlp_inputs(X, R))).mean(0).numpy().astype(float)
    return out * sd + mu


def test_inputs_same_transform():
    X, R = _inputs(200)
    rt = MlpResidual([np.zeros((1, 6, 1))], [np.zeros((1, 1, 1))], 0, 1, M.LD0, M.LD1, np.zeros(1))
    np.testing.assert_allclose(rt.inputs(X, R), M.mlp_inputs(X, R), rtol=1e-6, atol=1e-7)


def test_shipped_parity_torch_vs_numpy():
    """Shipped weights: torch float32 ensemble mean == numpy float64 runtime within 1e-5 (incl. tau -0.2 and 8)."""
    with np.load(SHIPPED_NPZ) as z:
        n = int(z["n_layers"])
        W, b = [z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)]
        mu, sd = float(z["mu"]), float(z["sd"])
    X, R = _inputs(2000, seed=1)
    ref = _torch_resid(W, b, mu, sd, X, R)
    got = MlpResidual.load(SHIPPED_NPZ).predict(X, R)
    assert np.max(np.abs(got - ref)) <= TOL
    for t in (-0.2, 8.0):
        assert np.any(X[:, 3] == t)


def _synthetic_frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ha in (0, 5, 10, 15, 20, 25, 30):
        for f in (1.0, 2.8, 5.6, 8.0):
            d = float(rng.choice([2.5, 5.0, 9.0, 21.5]))
            m = np.linspace(0, 6, 12)
            rows += [{FEATURES[0]: ha, FEATURES[1]: f, FEATURES[2]: d, FEATURES[3]: v, TARGET: 1.3 * v + 0.01 * ha}
                     for v in m]
    return pd.DataFrame(rows)


def test_export_roundtrip_parity(tmp_path):
    """Training path: fit (2 epochs, CPU) -> write_npz -> MlpResidual.load equals the torch predictor."""
    frame = _synthetic_frame()
    X = frame[FEATURES].to_numpy(float)
    R = 0.4 + 0.5 * X[:, 0] / 30
    t = frame[TARGET].to_numpy(float) - X[:, 3] / R
    fit = M.fit_mlp(frame, M.mlp_inputs(X, R), t, np.ones(len(t)), seed=3, device="cpu", max_epochs=2)
    sha = M.write_npz(fit, tmp_path / "mlp.npz")
    assert len(sha) == 64 and len(fit.best_epochs) == M.MLP_TRAIN["ensemble"]
    rt = MlpResidual.load(tmp_path / "mlp.npz")
    np.testing.assert_array_equal(rt.tau_axis, np.asarray(M.TABLE_AXES_S1["tau_meas"], float))
    Xq, Rq = _inputs(1000, seed=2)
    assert np.max(np.abs(rt.predict(Xq, Rq) - fit.predict_resid(M.mlp_inputs(Xq, Rq)))) <= TOL
    np.testing.assert_allclose(Xq[:, 3] / Rq + rt.predict(Xq, Rq), fit.predict_tau(Xq, Rq), atol=TOL)


def test_recipe_constants_are_spike_mlp_a():
    assert M.MLP_CFG == {"variant": "MLP_a", "width": 128, "depth": 3}
    assert M.MLP_TRAIN["ensemble"] == 5 and M.MLP_TRAIN["lr"] == 3e-3 and M.MLP_TRAIN["max_epochs"] == 1500
    assert M.MLP_TRAIN["patience"] == 150 and M.MLP_TRAIN["batch"] == 1024 and M.MLP_TRAIN["weight_decay"] == 1e-4


def test_cli_help():
    with pytest.raises(SystemExit):
        M.main(["--help"])


def test_default_out_is_not_shipped():
    shipped = (ROOT / "src" / "sprayod" / "models").resolve()
    assert M.DEFAULT_OUT.resolve() != shipped and shipped not in M.DEFAULT_OUT.resolve().parents
