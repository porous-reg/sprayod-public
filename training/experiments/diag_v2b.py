"""THROWAWAY spike (2026-11-17): where does the A1 V2b error come from?

    python -m training.experiments.diag_v2b

Compares on the 384 V2b points: shipped A1 (table), ET-C direct (same model, no table), and naive tau/R.
Then splits the A1 error by tau_meas bin, by condition, and by distance from the training grid.
Reads only; writes training/results/experiments/diag_v2b.json.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES, SEED, load_dataset
from training.experiments.physics_residual import COND, SPECS, fit_et_candidate, load_ratios
from training.v2b.evaluate import RUNS
from sprayod.a1 import condition_ratio
from sprayod.engine import Corrector
from sprayod.domain import Condition

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "diag_v2b.json"
BINS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8.5)]
HA, FS, DIA, MEAS = FEATURES


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else None


def by_bin(err, meas):
    return {f"{lo}-{hi}": rmse(err[(meas >= lo) & (meas < hi)]) for lo, hi in BINS}


def main():
    warnings.filterwarnings("ignore")
    runs = json.loads(Path(RUNS).read_text(encoding="utf-8"))
    rows = []
    for r in runs:
        for m, t in zip(r["measured_od"], r["true_od"]):
            rows.append({"cond": r["cond"], "range": r["range"], HA: r["half_angle_deg"], FS: r["f_stop"],
                         DIA: r["diameter_um"], MEAS: m, "true": t})
    v = pd.DataFrame(rows)
    corr = Corrector()
    a1 = np.empty(len(v))
    for (c, ha, f, d), g in v.groupby(["cond", HA, FS, DIA]):
        a1[g.index] = corr.correct(g[MEAS].to_numpy(np.float32)[None, None, :], Condition(ha, f, d)).tau_true.ravel()
    conds = v[[HA, FS, DIA]].drop_duplicates()
    rv = pd.DataFrame([(h, f, d, condition_ratio(h, f, d)) for h, f, d in conds.to_numpy()], columns=[*COND, "R"])
    v = v.merge(rv, left_on=[HA, FS, DIA], right_on=COND, how="left")
    df = load_dataset()
    model = fit_et_candidate(df, pd.concat([load_ratios(), rv], ignore_index=True), SPECS["C_add"], SEED)
    et = model.predict(v[FEATURES].to_numpy(float))
    naive = (v[MEAS] / v["R"]).clip(0, 8).to_numpy()
    y, meas = v["true"].to_numpy(), v[MEAS].to_numpy()
    res = {"overall": {"a1_table": rmse(a1 - y), "et_direct": rmse(et - y), "naive_tau_over_R": rmse(naive - y)},
           "by_bin": {"a1_table": by_bin(a1 - y, meas), "et_direct": by_bin(et - y, meas),
                      "naive": by_bin(naive - y, meas)},
           "et_cv": model.cv}
    # distance from the grid, per axis, in units of the local grid spacing (0 = on a node, 0.5 = midway)
    levels = {HA: np.array(sorted(df[HA].unique()), float), FS: np.array(sorted(df[FS].unique()), float),
              DIA: np.log(np.array(sorted(df[DIA].unique()), float))}

    def frac(x, lv):
        i = np.clip(np.searchsorted(lv, x) - 1, 0, len(lv) - 2)
        f = (x - lv[i]) / (lv[i + 1] - lv[i])
        return np.minimum(f, 1 - f)

    v["err"] = a1 - y
    per = v.groupby(["cond", "range"]).agg(**{HA: (HA, "first"), FS: (FS, "first"), DIA: (DIA, "first"),
                                             "R": ("R", "first"), "rmse": ("err", rmse),
                                             "bias": ("err", "mean"), "meas_max": (MEAS, "max")}).reset_index()
    per["g_ha"] = frac(per[HA].to_numpy(), levels[HA])
    per["g_f"] = frac(per[FS].to_numpy(), levels[FS])
    per["g_d"] = frac(np.log(per[DIA].to_numpy()), levels[DIA])
    r2 = per[per["range"] == 2]
    res["range2_spearman_rmse_vs"] = {k: float(r2["rmse"].corr(r2[k], method="spearman"))
                                      for k in [HA, FS, DIA, "R", "g_ha", "g_f", "g_d", "meas_max"]}
    res["worst_range2"] = r2.sort_values("rmse", ascending=False).head(8).round(4).to_dict("records")
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["overall", "by_bin", "range2_spearman_rmse_vs"]}, indent=1))
    print(pd.DataFrame(res["worst_range2"]).to_string())


if __name__ == "__main__":
    main()
