"""S2: the A1 residual table on TABLE_AXES_S1 filled from the smooth GP (training.a2.gp.ResidualGP).

    python -m training.a2.export_s2 [--gp DIR] [--out-models PATH] [--workers 12]

Same file format as S1 (lut.npz key resid_od + the four axes, model_card.json); the runtime is
unchanged (engine a1_resid_nunes: exact Nunes R per condition + this residual table). The GP is
loaded from --gp if it holds a saved model (python -m training.a2.gp), else fitted on all rows
of the training CSV and saved there. Node R: training.a2.export_s1.node_ratios_for (cached).
Default output is the git-ignored staging folder training/results/a2/s2_models/. S2 is not shipped
(R10); write_model refuses a folder that holds the a2_mlp model.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.a2.export_s1 import A1_BASE_CARD, node_ratios_for, s1_card, table_nodes, write_model
from training.a2.gp import DEFAULT_SAVE, INPUT_DOC, ResidualGP
from training.data import load_dataset
from training.experiments.physics_residual import COND, load_ratios
from training.export_a1 import refuse_a2_mlp_dir
from training.export_lut import log
from training.lut import AXIS_KEYS, TABLE_AXES_S1, support_table

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "training" / "results" / "a2" / "s2_models"
COND_BATCH = 500  # conditions per GP predict call (500 x 411 rows)


def s2_card(base: dict, table: np.ndarray, axes: dict, gp: ResidualGP) -> dict:
    import torch

    card = s1_card(base, table, axes)  # table axes and sizes as S1
    card.pop("et", None)
    card["table"] = "S2"
    card["gp"] = {"kernel": "matern52_ard + white noise", "mean": "linear",
                  "inputs": gp.inputs, "input_scaling": INPUT_DOC[gp.inputs],
                  "target": "tau_true - tau_meas / R", "n_train": int(len(gp.t)), "n_hyp": gp.n_hyp,
                  "hyp_iters": gp.hyp_iters, "seed": gp.seed, **gp.describe()}
    card["software"] = {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "torch": torch.__version__}
    return card


def fill_table(gp: ResidualGP, axes: dict, node_R: pd.DataFrame) -> np.ndarray:
    """resid_od on every node: the GP mean at (HA, N_eq, d, tau) with the node's Nunes R."""
    ha, ne, dd, tau = (np.asarray(axes[k], float) for k in AXIS_KEYS)
    rmap = {tuple(np.round(c, 6)): float(r) for c, r in zip(node_R[COND].to_numpy(float), node_R["R"].to_numpy(float))}
    conds = np.array([(h, f, d) for h in ha for f in ne for d in dd])  # C order = table order
    Rc = np.array([rmap[tuple(np.round(c, 6))] for c in conds])
    out = np.empty((len(conds), len(tau)), dtype=np.float32)
    t0 = time.perf_counter()
    for s in range(0, len(conds), COND_BATCH):
        c = conds[s:s + COND_BATCH]
        X = np.column_stack([np.repeat(c, len(tau), axis=0), np.tile(tau, len(c))])
        out[s:s + len(c)] = gp.predict(X, R=np.repeat(Rc[s:s + COND_BATCH], len(tau))).reshape(len(c), len(tau))
        if (s // COND_BATCH) % 5 == 0:
            log(f"  {s + len(c)}/{len(conds)} conditions, {time.perf_counter() - t0:.0f} s")
    return out.reshape(len(ha), len(ne), len(dd), len(tau))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.export_s2")
    ap.add_argument("--gp", type=Path, default=DEFAULT_SAVE)
    ap.add_argument("--out-models", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    refuse_a2_mlp_dir(args.out_models)
    t0 = time.perf_counter()
    axes = TABLE_AXES_S1
    node_R = node_ratios_for(table_nodes(axes), args.workers)
    df = load_dataset()
    if (args.gp / "gp.npz").exists():
        gp = ResidualGP.load(args.gp)
        log(f"GP loaded from {args.gp}")
    else:
        log(f"Fitting the GP on all {len(df)} rows ...")
        gp = ResidualGP().fit(df, load_ratios())
        gp.save(args.gp)
        log(f"  fit {gp.fit_seconds:.0f} s, saved to {args.gp}")
    log(f"Building S2 residual table {tuple(len(axes[k]) for k in AXIS_KEYS)} ...")
    table = fill_table(gp, axes, node_R)
    assert len(support_table(df)) == 840 and np.all(np.isfinite(table))
    base = json.loads(A1_BASE_CARD.read_text(encoding="utf-8"))
    if base.get("engine") != "a1_resid_nunes":
        raise RuntimeError(f"A1 base card engine {base.get('engine')!r} is not a1_resid_nunes")
    size = write_model(Path(args.out_models), table, axes, s2_card(base, table, axes, gp))
    log(f"lut.npz {size / 2**20:.2f} MiB written to {args.out_models}; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
