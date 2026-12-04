"""S1: the A1 residual table on denser axes (TABLE_AXES_S1). Runtime code is unchanged.

    python -m training.a2.export_s1 [--out-models PATH] [--workers 12]

Same model as training.export_a1: ET-C (SPECS["C_add"], all 840 grid conditions, seed SEED,
N_ESTIMATORS trees). Its raw tree output is evaluated on every TABLE_AXES_S1 node and written
as lut.npz (key resid_od + the four axes) with model_card.json. Default output is the
git-ignored training/results/a2/s1_models/. Shipping (copy into src/sprayod/models) is a
separate, manual step after training.a2.select shows a lower pooled V2+V2b RMSE.

Node Nunes R: cached in training/results/a2/s1_node_ratios.csv (resumable). Values already in
the A1 cache training/results/experiments/etc_node_ratios.csv are reused. New nodes are
computed with training.nunes.compare.nunes_ratios (pyramid_tan), one batch per (N_eq, d) with
all half-angles of the axis plus an HA 30 row, so theta_max is the same as for the grid table.

The card starts from the A1 base card (tests/data/a1_model/model_card.json, the post-AL ET card
shipped in ac565e1; src/sprayod/models ships the a2_mlp engine since A2 Task 11): engine, R method,
support, trusted range and all other fields stay; the table fields are replaced and
"table": "S1" is added.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from training.data import SEED, load_dataset
from training.experiments.etc_table import NODE_CSV as A1_NODE_CSV
from training.experiments.physics_residual import COND, SPECS, design, fit_et_candidate, load_ratios, lookup_ratio
from training.export_a1 import N_ESTIMATORS, refuse_a2_mlp_dir
from training.export_lut import BUILD_BATCH, log
from training.lut import AXIS_KEYS, TABLE_AXES_S1, build_table, support_table

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "training" / "results" / "a2"
S1_NODE_CSV = RES / "s1_node_ratios.csv"
DEFAULT_OUT = RES / "s1_models"
A1_BASE_CARD = ROOT / "tests" / "data" / "a1_model" / "model_card.json"  # last A1 card (ac565e1)
_ROUND = 6


def _key(c) -> tuple[float, float, float]:
    return tuple(round(float(v), _ROUND) for v in c)


def _ratio_group(fs: float, d: float, has: list[float]) -> list[tuple[float, float, float, float]]:
    """R for all half-angles of one (N_eq, d); the HA 30 row keeps theta_max equal to the grid table's."""
    from training.nunes.compare import nunes_ratios

    rows = [(float(h), fs, d) for h in has]
    r = nunes_ratios(pd.DataFrame(rows + [(30.0, fs, d)], columns=COND), "pyramid_tan")
    r = {_key(c): float(v) for c, v in zip(r[COND].to_numpy(float), r["ratio"].to_numpy(float))}
    return [(*c, r[_key(c)]) for c in rows]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=[*COND, "R"])


def node_ratios_for(nodes, workers: int = 12, cache: Path = S1_NODE_CSV,
                    reuse: tuple[Path, ...] = (A1_NODE_CSV,)) -> pd.DataFrame:
    """Nunes R (COND + "R") for every node; missing ones are computed and appended to ``cache``."""
    nodes = sorted({_key(c) for c in nodes})
    known: dict[tuple, float] = {}
    for p in (*reuse, cache):  # the S1 cache last: its values win
        df = _read(p)
        known.update({_key(c): float(v) for c, v in zip(df[COND].to_numpy(float), df["R"].to_numpy(float))})
    todo: dict[tuple[float, float], list[float]] = {}
    for h, f, d in nodes:
        if (h, f, d) not in known:
            todo.setdefault((f, d), []).append(h)
    n_todo = sum(len(v) for v in todo.values())
    log(f"node ratios: {len(nodes)} nodes, {n_todo} to compute in {len(todo)} (N_eq, d) groups, {workers} workers")
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        t0, n = time.perf_counter(), 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_ratio_group, f, d, has) for (f, d), has in todo.items()]
            for fut in as_completed(futs):
                rows = fut.result()
                pd.DataFrame(rows, columns=[*COND, "R"]).to_csv(cache, mode="a", header=not cache.exists(),
                                                                 index=False)
                known.update({_key(r[:3]): r[3] for r in rows})
                n += len(rows)
                if n == n_todo or n % 2000 < len(rows):
                    el = time.perf_counter() - t0
                    log(f"  {n}/{n_todo} done, {el / 60:.1f} min, eta {el / n * (n_todo - n) / 60:.1f} min")
    out = pd.DataFrame([(*c, known[c]) for c in nodes], columns=[*COND, "R"])
    if not ((out["R"] > 0) & (out["R"] <= 1)).all():
        raise ValueError("non-physical node ratio")
    return out


def table_nodes(axes: dict) -> list[tuple[float, float, float]]:
    return [(float(h), float(f), float(d)) for h in axes["half_angle_deg"] for f in axes["n_eq"]
            for d in axes["diameter_um"]]


def write_model(out: Path, table: np.ndarray, axes: dict, card: dict) -> int:
    refuse_a2_mlp_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_card = out / "lut.tmp.npz", out / "model_card.tmp.json"
    np.savez_compressed(tmp_npz, resid_od=table.astype(np.float32),
                        **{k: np.asarray(axes[k], dtype=np.float64) for k in AXIS_KEYS})
    tmp_card.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp_npz, out / "lut.npz")
    os.replace(tmp_card, out / "model_card.json")
    return (out / "lut.npz").stat().st_size


def s1_card(base: dict, table: np.ndarray, axes: dict) -> dict:
    card = dict(base)
    tau = np.asarray(axes["tau_meas"], float)
    card.update({
        "table": "S1",
        "table_axes_shape": list(table.shape),
        "table_axis_sizes": {k: int(len(axes[k])) for k in AXIS_KEYS},
        "table_axes": {
            "half_angle_deg_step": float(np.round(np.diff(axes["half_angle_deg"])[0], 6)),
            "n_eq_step": float(np.round(np.diff(axes["n_eq"])[0], 6)),
            "diameter_um": [float(v) for v in axes["diameter_um"]],
        },
        "tau_step": float(np.round(tau[1] - tau[0], 6)),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__},
    })
    return card


def fit_table(df: pd.DataFrame, ratios: pd.DataFrame, axes: dict = TABLE_AXES_S1,
              n_estimators: int = N_ESTIMATORS, cv: bool = True) -> np.ndarray:
    """ET-C (SPECS["C_add"], seed SEED) fit on all rows of ``df``; raw tree output on every ``axes`` node.

    cv=False skips the internal grouped CV (needed for frames with off-grid angles).
    ``ratios`` (COND + "R") must hold R for every training condition and every table node.
    """
    spec = SPECS["C_add"]
    log(f"Fitting ET-C on all {len(df)} rows (seed {SEED}, {n_estimators} trees) ...")
    model = fit_et_candidate(df, ratios, spec, SEED, n_estimators=n_estimators, cv=cv)

    def resid(X: np.ndarray) -> np.ndarray:
        Z, _ = design(X, lookup_ratio(X, ratios), spec.extras)
        return model.tree.predict(Z)

    log(f"Building S1 residual table {tuple(len(axes[k]) for k in AXIS_KEYS)} ...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in log", category=RuntimeWarning)
        return build_table(resid, axes, batch=BUILD_BATCH).astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.export_s1")
    ap.add_argument("--out-models", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    refuse_a2_mlp_dir(args.out_models)  # early, before the fit (write_model checks again)
    t0 = time.perf_counter()
    axes = TABLE_AXES_S1
    nodes = node_ratios_for(table_nodes(axes), args.workers)
    df = load_dataset()
    ratios = pd.concat([nodes, load_ratios()], ignore_index=True)  # grid csv last, as in export_a1
    table = fit_table(df, ratios, axes)
    assert len(support_table(df)) == 840 and np.all(np.isfinite(table))
    base = json.loads(A1_BASE_CARD.read_text(encoding="utf-8"))
    if base.get("engine") != "a1_resid_nunes":
        raise RuntimeError(f"A1 base card engine {base.get('engine')!r} is not a1_resid_nunes")
    size = write_model(Path(args.out_models), table, axes, s1_card(base, table, axes))
    log(f"lut.npz {size / 2**20:.2f} MiB written to {args.out_models}; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
