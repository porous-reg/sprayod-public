"""V2 option A: score candidate models (trained on all 840 grid conditions) on the 48 off-grid runs.

    python -m training.v2.compare_models [--et-only] [--device cuda]
    # writes training/results/v2/v2_models.json

Candidates: shipped LUT (reference), Extra Trees A/B/C (training/experiments/physics_residual.py
specs), the A hybrid (fit_hybrid) and the B/C physics-residual hybrids. Training uses every
grid row, as the shipped LUT does; ID 470 stays in (an ET-only "without 470" run is added).
The Nunes ratio R of each off-grid condition is computed with training/nunes/compare.py,
with HA30 added so theta_max matches the grid table.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES, SEED, TARGET, load_dataset
from training.experiments.physics_residual import (
    COND, SPECS, fit_et_candidate, fit_hybrid_candidate, load_ratios, lookup_ratio,
)
from training.nunes.compare import ANOMALOUS_CONDITIONS, drop_conditions, nunes_ratios

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2" / "v2_runs.json"
OUT = ROOT / "training" / "results" / "v2" / "v2_models.json"
THRESHOLD = 0.13185  # 1.5 x V1 LUT hold-out RMSE (v2_eval.json)


def _stats(err: np.ndarray) -> dict:
    return {"n": int(err.size), "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "max_abs": float(np.max(np.abs(err)))}


def v2_frame() -> pd.DataFrame:
    rows = []
    for r in json.loads(RUNS.read_text(encoding="utf-8")):
        for m, t in zip(r["measured_od"], r["true_od"]):
            rows.append((r["half_angle_deg"], r["f_stop"], r["diameter_um"], m, t, r["cond"], r["range"]))
    return pd.DataFrame(rows, columns=[*FEATURES, TARGET, "cond", "range"])


def ratios_with_v2(v2: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Grid ratio table + off-grid R; returns the max |R - csv| on two recomputed grid checks."""
    grid = load_ratios()
    checks = grid[COND].iloc[[0, len(grid) - 1]]
    conds = pd.concat([v2[COND].drop_duplicates(), checks], ignore_index=True)
    new = nunes_ratios(conds, "pyramid_tan").rename(columns={"ratio": "R"})[[*COND, "R"]]
    chk = new.tail(len(checks)).reset_index(drop=True)
    drift = float(np.max(np.abs(chk["R"].to_numpy() - grid["R"].iloc[[0, len(grid) - 1]].to_numpy())))
    return pd.concat([grid, new.head(len(new) - len(checks))], ignore_index=True), drift


def score(pred: np.ndarray, v2: pd.DataFrame) -> dict:
    err = np.asarray(pred, float) - v2[TARGET].to_numpy(float)
    out = {"all": _stats(err),
           "by_range": {f"range{k}": _stats(err[v2["range"].to_numpy() == k]) for k in (1, 2)},
           "by_condition": {c: _stats(err[v2["cond"].to_numpy() == c]) for c in sorted(v2["cond"].unique())}}
    out["pass"] = out["all"]["rmse"] <= THRESHOLD
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--et-only", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    df, v2 = load_dataset(), v2_frame()
    ratios, drift = ratios_with_v2(v2)
    X = v2[FEATURES].to_numpy(float)
    res: dict = {"threshold": THRESHOLD, "train_rows": len(df), "v2_points": len(v2),
                 "nunes_recompute_drift": drift, "models": {}, "timing_s": {}}
    print(f"train {len(df)} rows, V2 {len(v2)} points, R recompute drift {drift:.2e}", flush=True)

    from sprayod.domain import Condition
    from sprayod.engine import Corrector

    corr = Corrector()
    lut = np.concatenate([corr.correct(g[FEATURES[3]].to_numpy(float), Condition(*k)).tau_true
                          for k, g in v2.groupby(COND, sort=False)])
    order = np.concatenate([g.index.to_numpy() for _, g in v2.groupby(COND, sort=False)])
    res["models"]["lut_shipped"] = score(lut[np.argsort(order)], v2)

    def record(name: str, predict, t: float) -> None:
        res["models"][name] = score(predict(X), v2)
        res["timing_s"][name] = time.perf_counter() - t
        print(f"{name:<22} RMSE {res['models'][name]['all']['rmse']:.4f}", flush=True)
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    no470 = drop_conditions(df, ANOMALOUS_CONDITIONS).reset_index(drop=True)
    for tag, frame in (("", df), ("_no470", no470)):
        for name in ("A_baseline", "B_mult", "C_add"):
            t = time.perf_counter()
            record(f"et_{name}{tag}", fit_et_candidate(frame, ratios, SPECS[name], SEED).predict, t)
    if not args.et_only:
        for name in ("A_baseline", "B_mult", "C_add"):
            t = time.perf_counter()
            model = fit_hybrid_candidate(df, ratios, SPECS[name], SEED, device=args.device)
            record(f"hybrid_{name}", model.predict, t)
            res["models"][f"hybrid_{name}"]["tree_weight"] = model.tree_weight
    res["timing_s"]["total"] = time.perf_counter() - t0
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
