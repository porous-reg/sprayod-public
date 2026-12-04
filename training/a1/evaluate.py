"""Offline validation of A1 (report only).

    python -m training.a1.evaluate     # writes training/results/a1/a1_eval.json (git-ignored)

Blocks: v1_cv (grouped 5-fold, full A1 path), leave_one_ha_out, v2 (selection set), v3, mass, origin.
Held-out grid conditions lie on table nodes, so the fold curve is built on the table tau axis from the
fold tree and the grid R, exactly as the runtime does, and the held-out measured OD is interpolated on it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sprayod import a1
from sprayod.domain import Condition
from sprayod.engine import Corrector
from training.data import FEATURES, SEED, TARGET, cv_folds, load_dataset
from training.experiments.physics_residual import COND, SPECS, design, fit_et_candidate, load_ratios, lookup_ratio
from training.lut import TABLE_AXES

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "a1" / "a1_eval.json"
V3_RUNS = ROOT / "training" / "results" / "v3" / "v3_runs.json"
V1_MODEL = ROOT / "tests" / "data" / "v1_model"
BINS = ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8.0001))
BIN_NAMES = ("0-1", "1-2", "2-4", "4-6", "6-8")
V2_STOP = 0.20
HA = FEATURES[0]
MEAS = FEATURES[3]


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ helpers
def mass_closure(pred: np.ndarray, true: np.ndarray, groups: np.ndarray) -> dict:
    """sum(pred) / sum(true) - 1 per group, plus mean|.|, max|.| and the pooled value."""
    pred, true, groups = np.asarray(pred, float), np.asarray(true, float), np.asarray(groups)
    per = {str(g): float(pred[groups == g].sum() / true[groups == g].sum() - 1.0) for g in np.unique(groups)}
    vals = np.array(list(per.values()))
    return {"per_group": per, "mean_abs": float(np.mean(np.abs(vals))), "max_abs": float(np.max(np.abs(vals))),
            "pooled": float(pred.sum() / true.sum() - 1.0)}


def origin_bias(curves: dict) -> dict:
    """curves: name -> (tau_axis, c before the origin rule). Reports c(0) over all curves."""
    c0 = np.array([float(np.asarray(c, float)[int(np.flatnonzero(np.asarray(ax) == 0.0)[0])])
                   for ax, c in curves.values()])
    return {"n": int(c0.size), "n_fired": int(np.count_nonzero(c0 > 0)), "max_c0": float(c0.max()),
            "mean_c0": float(c0.mean())}


def _err_stats(err: np.ndarray) -> dict:
    return {"n": int(err.size), "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "max_abs": float(np.max(np.abs(err)))}


def _bins(err: np.ndarray, binvar: np.ndarray) -> dict:
    return {nm: (_err_stats(err[(binvar >= lo) & (binvar < hi)]) if np.any((binvar >= lo) & (binvar < hi)) else None)
            for nm, (lo, hi) in zip(BIN_NAMES, BINS)}


def _block(err: np.ndarray, conds: np.ndarray, binvar: np.ndarray) -> dict:
    out = _err_stats(err)
    per = [np.mean(err[conds == c] ** 2) for c in np.unique(conds)]
    out["cond_weighted_rmse"] = float(np.sqrt(np.mean(per)))
    out["n_conditions"] = len(per)
    out["by_tau_bin"] = _bins(err, binvar)
    return out


def _cond_ids(df: pd.DataFrame) -> np.ndarray:
    return df.groupby(COND, sort=True).ngroup().to_numpy()


# ------------------------------------------------------------------ grid hold-out
def heldout_predictions(train: pd.DataFrame, test: pd.DataFrame, ratios: pd.DataFrame) -> np.ndarray:
    """A1 path for held-out rows: fit ET-C on train, per-condition table-axis curve, interp."""
    spec = SPECS["C_add"]
    model = fit_et_candidate(train, ratios, spec, SEED)
    axis = TABLE_AXES["tau_meas"]
    pred = np.empty(len(test))
    for idx in test.groupby(COND, sort=False).indices.values():
        sub = test.iloc[idx]
        ha, fs, d = (float(v) for v in sub[COND].iloc[0])
        X = np.column_stack([np.full(axis.size, ha), np.full(axis.size, fs), np.full(axis.size, d), axis])
        R = lookup_ratio(X, ratios)
        Z, _ = design(X, R, spec.extras)
        curve = a1.assemble_curve(axis, model.tree.predict(Z), float(R[0]))
        pred[idx] = np.interp(sub[MEAS].to_numpy(float), axis, curve)
    return pred


def _score_grid(df: pd.DataFrame, pred: np.ndarray) -> dict:
    return _block(pred - df[TARGET].to_numpy(float), _cond_ids(df), df[MEAS].to_numpy(float))


def v1_cv(df: pd.DataFrame, ratios: pd.DataFrame) -> dict:
    pred = np.full(len(df), np.nan)
    folds = []
    for k, (tr, va) in enumerate(cv_folds(df, 5, SEED), start=1):
        t0 = time.perf_counter()
        te = df.iloc[va].reset_index(drop=True)
        pred[va] = heldout_predictions(df.iloc[tr].reset_index(drop=True), te, ratios)
        f = _score_grid(te, pred[va])
        folds.append(f["rmse"])
        log(f"  v1_cv fold {k}: rmse {f['rmse']:.4f} ({time.perf_counter() - t0:.0f}s)")
    out = _score_grid(df, pred)
    out["fold_rmse"] = folds
    out["fold_rmse_mean"] = float(np.mean(folds))
    return out


def leave_one_ha_out(df: pd.DataFrame, ratios: pd.DataFrame) -> dict:
    out = {}
    for ha in sorted(df[HA].unique()):
        te = df[df[HA] == ha].reset_index(drop=True)
        tr = df[df[HA] != ha].reset_index(drop=True)
        out[f"ha{ha:g}"] = _score_grid(te, heldout_predictions(tr, te, ratios))
        log(f"  HA {ha:g}: rmse {out[f'ha{ha:g}']['rmse']:.4f}")
    return out


# ------------------------------------------------------------------ V2 / V3 / mass / origin
def predict_v2(corr: Corrector | None, v2: pd.DataFrame) -> np.ndarray:
    pred = v2[MEAS].to_numpy(float).copy()
    if corr is None:
        return pred
    for idx in v2.groupby("cond", sort=False).indices.values():
        sub = v2.iloc[idx]
        ha, fs, d = (float(v) for v in sub[COND].iloc[0])
        pred[idx] = corr.correct(sub[MEAS].to_numpy(float), Condition(ha, fs, d)).tau_true
    return pred


def v2_block(pred: np.ndarray, v2: pd.DataFrame) -> dict:
    err = pred - v2[TARGET].to_numpy(float)
    conds, meas, tru = v2["cond"].to_numpy(), v2[MEAS].to_numpy(float), v2[TARGET].to_numpy(float)
    res = {"note": "selection set", "all": _block(err, conds, meas), "all_bins_true_od": _bins(err, tru)}
    for k in (1, 2):
        m = v2["range"].to_numpy() == k
        res[f"range{k}"] = _block(err[m], conds[m], meas[m])
        res[f"range{k}"]["bins_true_od"] = _bins(err[m], tru[m])
    return res


def v3_block(corr: Corrector) -> dict:
    runs = json.loads(V3_RUNS.read_text(encoding="utf-8"))
    refs = {(r["group"], r["range"]): r for r in runs if r.get("kind") == "reference"}

    def tau(r):
        return corr.correct(np.asarray(r["measured_od"], float),
                            Condition(r["half_angle_deg"], r["f_stop"], r["diameter_um"])).tau_true.astype(float)

    by_cfg: dict = {}
    for r in (r for r in runs if r.get("kind") == "config"):
        ref = refs[(r["group"], r["range"])]
        c = by_cfg.setdefault(r["config"], {"z_mm": r["z_mm"], "meas": [], "true": []})
        c["meas"].append(np.asarray(r["measured_od"], float) - np.asarray(ref["measured_od"], float))
        c["true"].append(tau(r) - tau(ref))
    cfg_out, by_z = {}, {}
    for name, c in by_cfg.items():
        m, t = np.concatenate(c["meas"]), np.concatenate(c["true"])
        cfg_out[name] = {"z_mm": c["z_mm"], "measured": _err_stats(m), "corrected": _err_stats(t)}
    for z in sorted({c["z_mm"] for c in by_cfg.values()}):
        sel = [v for v in cfg_out.values() if v["z_mm"] == z]
        by_z[f"z{int(z)}"] = {"configs": len(sel),
                              "measured_mean_mae": float(np.mean([v["measured"]["mae"] for v in sel])),
                              "corrected_mean_mae": float(np.mean([v["corrected"]["mae"] for v in sel])),
                              "corrected_max_mae": float(np.max([v["corrected"]["mae"] for v in sel])),
                              "corrected_mean_bias": float(np.mean([v["corrected"]["bias"] for v in sel]))}
    allm = np.concatenate([x for c in by_cfg.values() for x in c["meas"]])
    allt = np.concatenate([x for c in by_cfg.values() for x in c["true"]])
    return {"all_measured": _err_stats(allm), "all_corrected": _err_stats(allt), "by_z": by_z, "by_config": cfg_out}


def origin_block(corr: Corrector, ratios: pd.DataFrame) -> dict:
    """c(0) = resid(0) before the origin rule, over all grid conditions (shipped residual table)."""
    curves = {}
    for row in ratios.itertuples(index=False):
        ha, fs, d = float(row[0]), float(row[1]), float(row[2])
        axis, resid = corr.lut.curve(Condition(ha, fs, d))
        curves[(ha, fs, d)] = (axis, axis / float(row.R) + resid)
    return origin_bias(curves)


def main(argv: list[str] | None = None) -> int:
    from training.v2.compare_models import score, v2_frame

    t0 = time.perf_counter()
    df, ratios, v2 = load_dataset(), load_ratios(), v2_frame()
    corr = Corrector()
    log(f"engine {corr.engine}; {len(df)} rows, {len(v2)} V2 points")

    res: dict = {"model_sha256": corr.model_sha256}
    pred_a1 = predict_v2(corr, v2)
    res["v2"] = v2_block(pred_a1, v2)
    res["v2"]["score_compare_models"] = score(pred_a1, v2)["all"]
    rm = res["v2"]["all"]["rmse"]
    log(f"V2 shipped A1 RMSE {rm:.4f} (R1 {res['v2']['range1']['rmse']:.4f}, R2 {res['v2']['range2']['rmse']:.4f})")
    if rm > V2_STOP:
        res["stopped"] = f"V2 RMSE {rm:.4f} > {V2_STOP}"
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        log("STOP: " + res["stopped"])
        return 1

    true, groups = v2[TARGET].to_numpy(float), v2["cond"].to_numpy()
    res["mass"] = {"none": mass_closure(predict_v2(None, v2), true, groups),
                   "v1": mass_closure(predict_v2(Corrector(model_dir=V1_MODEL), v2), true, groups),
                   "a1": mass_closure(pred_a1, true, groups)}
    res["v3"] = v3_block(corr)
    res["origin"] = origin_block(corr, ratios)
    log("v1_cv ...")
    res["v1_cv"] = v1_cv(df, ratios)
    log("leave_one_ha_out ...")
    res["leave_one_ha_out"] = leave_one_ha_out(df, ratios)
    res["elapsed_s"] = time.perf_counter() - t0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    cv = res["v1_cv"]
    log(f"v1_cv rmse {cv['rmse']:.4f} cond-w {cv['cond_weighted_rmse']:.4f} mae {cv['mae']:.4f} bias {cv['bias']:+.4f}"
        f" fold-mean {cv['fold_rmse_mean']:.4f} bins " + " ".join(f"{k}:{v['rmse']:.3f}" for k, v in cv["by_tau_bin"].items() if v))
    for k, v in res["leave_one_ha_out"].items():
        log(f"  LOHO {k}: rmse {v['rmse']:.4f} cond-w {v['cond_weighted_rmse']:.4f} bias {v['bias']:+.4f}")
    for k in ("all", "range1", "range2"):
        v = res["v2"][k]
        log(f"V2 {k}: rmse {v['rmse']:.4f} mae {v['mae']:.4f} bias {v['bias']:+.4f} cond-w {v['cond_weighted_rmse']:.4f}"
            " bins(meas) " + " ".join(f"{b}:{s['rmse']:.3f}" for b, s in v["by_tau_bin"].items() if s))
    log("V2 bins(true) " + " ".join(f"{b}:{s['rmse']:.3f}" for b, s in res["v2"]["all_bins_true_od"].items() if s))
    v3 = res["v3"]
    log(f"V3 all: measured MAE {v3['all_measured']['mae']:.4f} corrected MAE {v3['all_corrected']['mae']:.4f}")
    for z, v in v3["by_z"].items():
        log(f"V3 {z}: meas MAE {v['measured_mean_mae']:.4f} corrected MAE {v['corrected_mean_mae']:.4f} "
            f"max {v['corrected_max_mae']:.4f} bias {v['corrected_mean_bias']:+.4f}")
    for k, v in res["mass"].items():
        log(f"mass {k}: mean|.| {v['mean_abs']:.4f} max|.| {v['max_abs']:.4f} pooled {v['pooled']:+.4f}")
    log(f"origin: {res['origin']}")
    log(f"wrote {OUT} ({res['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
