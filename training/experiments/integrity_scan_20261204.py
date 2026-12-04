"""Integrity scan of the training pairs (2026-12-04, after the ID 470 data error).

    python -m training.experiments.integrity_scan_20261204

Reads merge.training_frame(include_selection=True) WITHOUT csv_fixes (so the known ID 470 error must be found).
Per run (condition + tau_true range, 8 or 9 pairs) it computes the ratio q = tau_meas / tau_true at tau_true > 0 and checks:
  1. monotonicity: tau_meas must increase with tau_true (a drop larger than 0.05 is flagged);
  2. grid-neighbour consistency (CSV grid only): q of the run vs the mean q of the runs at the neighbouring f-numbers
     (N - 0.5, N + 0.5; same half-angle, diameter, tau_true); flagged if |log(q / q_nb)| > 0.15 on the median pair;
  3. range continuity: q at the last pair of range 1 vs the first pair of range 2 of the same condition (> 0.15 in log).
Thresholds are fixed here before the scan. No V2c, V2d or G data are read. Output: training/results/experiments/integrity_scan_20261204.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from training.a2 import merge

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "integrity_scan_20261204.json"
DROP_TOL, NB_TOL, RANGE_TOL = 0.05, 0.15, 0.15


def main() -> None:
    f = merge.training_frame(include_selection=True)
    c = list(f.columns)
    ha, n, d, t, m = c[:5]
    f = f.assign(rng=np.where(f[t] <= 4.0, 1, 2), d_r=f[d].round(2))
    f = f[f[t] > 0].copy()
    f["q"] = f[m] / f[t]
    flags = []
    runs = f.groupby([ha, n, "d_r", "rng", "source"], sort=True)
    for key, g in runs:
        g = g.sort_values(t)
        drop = np.diff(g[m].to_numpy())
        if (drop < -DROP_TOL).any():
            flags.append({"check": "monotonic", "run": list(map(float, key[:4])) + [key[4]], "min_step": float(drop.min())})
    grid = f[f["source"] == "csv"]
    qmed = grid.groupby([ha, n, "d_r", "rng"])["q"].median()
    for (h, nn, dd, r), q in qmed.items():
        nb = [qmed.get((h, round(nn + s, 2), dd, r)) for s in (-0.5, 0.5)]
        nb = [v for v in nb if v is not None]
        if nb and abs(np.log(q / np.mean(nb))) > NB_TOL:
            flags.append({"check": "grid_neighbour", "run": [float(h), float(nn), float(dd), int(r)],
                          "q_median": float(q), "q_neighbours": [float(v) for v in nb]})
    for (h, nn, dd, src), g in f.groupby([ha, n, "d_r", "source"]):
        r1, r2 = g[g["rng"] == 1].sort_values(t), g[g["rng"] == 2].sort_values(t)
        if len(r1) and len(r2) and abs(np.log(r1["q"].iloc[-1] / r2["q"].iloc[0])) > RANGE_TOL:
            flags.append({"check": "range_continuity", "run": [float(h), float(nn), float(dd), src],
                          "q_end_r1": float(r1["q"].iloc[-1]), "q_start_r2": float(r2["q"].iloc[0])})
    doc = {"rows": int(len(f)), "runs": int(runs.ngroups), "thresholds": {"drop": DROP_TOL, "neighbour_log": NB_TOL,
           "range_log": RANGE_TOL}, "n_flags": len(flags), "flags": flags}
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{doc['rows']} pairs with tau_true > 0, {doc['runs']} runs; {len(flags)} flags")
    for x in flags:
        print(x)


if __name__ == "__main__":
    main()
