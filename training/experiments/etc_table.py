"""Spike: does ET-C keep its V2 score after it is baked into the shipped LUT format?

    python -m training.experiments.etc_table [--workers 8]

1. Nunes pyramid_tan ratio R on every table node condition (13 HA x 29 n_eq x 15 d), cached in
   training/results/experiments/etc_node_ratios.csv (resumable). Each worker batch gets an HA 30
   row so theta_max matches the grid table; grid conditions are checked against nunes_ratios.csv.
2. ET-C (SPECS["C_add"], all 840 grid conditions, seed SEED) -> raw table on TABLE_AXES ->
   the shipped monotone step (make_monotone, DEFAULT_MONOTONE, support of all 840 conditions).
3. Score on the 384 V2 points: shipped LUT table, ET-C direct, ET-C table (all with the same
   table_predict where a table is used). Writes training/results/experiments/etc_table.json and
   the table to etc_table.npz. Touches nothing under src/ or tests/.
"""
from __future__ import annotations

import argparse
import warnings
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES, SEED, load_dataset
from training.experiments.physics_residual import COND, SPECS, fit_et_candidate, load_ratios
from training.lut import AXIS_KEYS, DEFAULT_MONOTONE, TABLE_AXES, build_table, make_monotone, support_table, \
    table_predict
from training.v2.compare_models import ratios_with_v2, score, v2_frame

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "training" / "results" / "experiments"
NODE_CSV = RES / "etc_node_ratios.csv"
OUT = RES / "etc_table.json"
SHIPPED = ROOT / "tests" / "data" / "v1_model" / "lut.npz"  # v1 LUT (key true_od); src now ships A1
HA, FS, DIA, MEAS = FEATURES
BATCH = 20


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _ratio_batch(rows: list[tuple[float, float, float]]) -> list[tuple[float, float, float, float]]:
    from training.nunes.compare import nunes_ratios

    pad = [(30.0, rows[0][1], rows[0][2])]  # keeps theta_max equal to the grid table's
    r = nunes_ratios(pd.DataFrame(rows + pad, columns=COND), "pyramid_tan")
    r = r.set_index(COND)["ratio"]
    return [(*c, float(r.loc[c])) for c in rows]


def node_ratios(workers: int) -> pd.DataFrame:
    nodes = [(float(h), float(f), float(d)) for h in TABLE_AXES["half_angle_deg"] for f in TABLE_AXES["n_eq"]
             for d in TABLE_AXES["diameter_um"]]
    done = pd.read_csv(NODE_CSV) if NODE_CSV.exists() else pd.DataFrame(columns=[*COND, "R"])
    have = {tuple(np.round(r, 6)) for r in done[COND].to_numpy(float)}
    todo = [c for c in nodes if tuple(np.round(c, 6)) not in have]
    log(f"node ratios: {len(nodes)} nodes, {len(todo)} to compute, {workers} workers")
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    t0, n = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_ratio_batch, b) for b in batches]
        for fut in as_completed(futs):
            rows = fut.result()
            pd.DataFrame(rows, columns=[*COND, "R"]).to_csv(NODE_CSV, mode="a", header=not NODE_CSV.exists(),
                                                             index=False)
            n += len(rows)
            el = time.perf_counter() - t0
            log(f"  {n}/{len(todo)} done, {el / 60:.1f} min, eta {el / n * (len(todo) - n) / 60:.1f} min")
    out = pd.read_csv(NODE_CSV).drop_duplicates(COND)
    assert len(out) == len(nodes), (len(out), len(nodes))
    if not ((out["R"] > 0) & (out["R"] <= 1)).all():
        raise ValueError("non-physical node ratio")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", message=".*encountered in log")  # unused log_meas column
    t0 = time.perf_counter()
    nodes = node_ratios(args.workers)
    grid = load_ratios()
    m = grid.merge(nodes, on=COND, suffixes=("_csv", "_node"))
    drift = float(np.max(np.abs(m["R_csv"] - m["R_node"]))) if len(m) else float("nan")
    log(f"grid conditions on table nodes: {len(m)}, max |R_node - R_csv| = {drift:.2e}")

    df, v2 = load_dataset(), v2_frame()
    v2_ratios, _ = ratios_with_v2(v2)  # grid csv + V2 off-grid R (needed only for the direct score)
    ratios = pd.concat([nodes, v2_ratios], ignore_index=True)
    log(f"fitting ET-C on {len(df)} rows ...")
    model = fit_et_candidate(df, ratios, SPECS["C_add"], SEED)
    log(f"ET-C CV {model.cv['cv_rmse_mean']:.4f}; building raw table ...")
    raw = build_table(model.predict, TABLE_AXES, batch=250_000)
    sup = support_table(df)
    table = make_monotone(raw, TABLE_AXES, sup, method=DEFAULT_MONOTONE).astype(np.float32)
    np.savez_compressed(RES / "etc_table.npz", true_od=table, raw=raw.astype(np.float32),
                        **{k: TABLE_AXES[k] for k in AXIS_KEYS})

    shipped = np.load(SHIPPED)["true_od"]
    X = v2[FEATURES].to_numpy(float)
    res = {"nodes": len(nodes), "grid_R_drift": drift, "monotone": DEFAULT_MONOTONE, "cv": model.cv,
           "models": {"lut_shipped_table": score(table_predict(shipped, TABLE_AXES, X), v2),
                      "etc_direct": score(model.predict(X), v2),
                      "etc_table_raw": score(table_predict(raw, TABLE_AXES, X), v2),
                      "etc_table": score(table_predict(table, TABLE_AXES, X), v2)},
           "monotone_change": {"max_abs": float(np.max(np.abs(table - raw))),
                               "mean_abs": float(np.mean(np.abs(table - raw)))},
           "timing_s": time.perf_counter() - t0}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res["models"].items():
        log(f"{k:<18} all {v['all']['rmse']:.4f} | R1 {v['by_range']['range1']['rmse']:.4f} "
            f"R2 {v['by_range']['range2']['rmse']:.4f} | max {v['all']['max_abs']:.3f}")
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
