"""V1 LUT evaluation: hybrid (fit on V1 train only) vs its 4-D lookup table on the V1 holdout.

Run from the repo root:  python -m training.lut_eval
Writes training/results/v1_lut_eval.json and training/results/lut_v1_eval_table.npz.

Leakage rule: the table is built from the hybrid fitted on the 11,416 V1 train
rows only. The holdout rows enter only as evaluation targets and, for the
monotonic breakdown, as the source of each holdout condition's observed
Measured-OD range (inputs only, no True OD).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from training.data import FEATURES, SEED, TARGET, load_dataset, split_conditions
from training.hybrid import fit_hybrid
from training.lut import TABLE_AXES, build_table, enforce_monotone, support_mask, support_table, table_predict
from training.metrics import metrics, regime_metrics

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LGB_MODEL = RESULTS_DIR / "lightgbm_v1_model.txt"
OD_GRID = np.arange(0, 8.0001, 0.05)
OD_RANGE = (0.0, 8.0)
TOLS = (0.0, 0.01, 0.05)
ACCEPT_RATIO = 1.02
BUILD_BATCH = 250_000


def log(msg: str) -> None:
    print(msg, flush=True)


def _abs_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return {"mean_abs": float(d.mean()), "p95_abs": float(np.percentile(d, 95)), "max_abs": float(d.max())}


def monotonic_breakdown(predict, conditions, od_grid, support, tols=TOLS) -> dict:
    """Violation rates of consecutive Measured-OD grid steps, split by observed support.

    A step i -> i+1 violates at tol t when pred[i+1] < pred[i] - t. A step is
    ``in_support`` when both grid points lie inside the condition's observed
    Measured-OD [min, max]; otherwise ``out_of_support``.
    """
    conditions = np.atleast_2d(np.asarray(conditions, dtype=float))
    n_c, n_g = len(conditions), len(od_grid)
    X = np.empty((n_c * n_g, 4), dtype=float)
    X[:, :3] = np.repeat(conditions, n_g, axis=0)
    X[:, 3] = np.tile(od_grid, n_c)
    pred = np.asarray(predict(X), dtype=float).reshape(n_c, n_g)
    inside = support_mask(X, support).reshape(n_c, n_g)
    step_in = inside[:, :-1] & inside[:, 1:]
    steps = np.diff(pred, axis=1)
    out = {}
    for t in tols:
        viol = steps < -t
        out[f"{t:g}"] = {
            "in_support": float(viol[step_in].mean()) if step_in.any() else None,
            "out_of_support": float(viol[~step_in].mean()) if (~step_in).any() else None,
            "all": float(viol.mean()),
        }
    out["steps"] = {"in_support": int(step_in.sum()), "out_of_support": int((~step_in).sum()),
                    "all": int(steps.size)}
    out["min_step"] = float(steps.min())
    return out


def evaluate(dry_run: bool = False) -> dict:
    """Fit hybrid on V1 train, build + monotone the table, evaluate on V1 holdout.

    ``dry_run`` skips the Extra Trees / LightGBM monotonic rows and writes no files.
    """
    t0 = time.perf_counter()
    train, test = split_conditions(load_dataset())
    log(f"V1 split: train {len(train)} rows, test {len(test)} rows")

    log("Fitting hybrid on V1 train only ...")
    model = fit_hybrid(train, SEED, log=log)
    fitted_rows = int(len(train))
    t_fit = time.perf_counter()

    log("Building table ...")
    raw = build_table(model.predict, TABLE_AXES, batch=BUILD_BATCH)
    lut = enforce_monotone(raw)
    t_build = time.perf_counter()

    X = test[FEATURES].to_numpy(dtype=float)
    y = test[TARGET].to_numpy(dtype=float)
    p_h = np.asarray(model.predict(X), dtype=float)
    p_l = table_predict(lut, TABLE_AXES, X)
    p_r = table_predict(raw, TABLE_AXES, X)
    hy = metrics(y, p_h)
    lu = metrics(y, p_l)
    ratio_rmse = lu["rmse"] / hy["rmse"]
    ratio_mae = lu["mae"] / hy["mae"]
    accepted = bool(ratio_rmse <= ACCEPT_RATIO and ratio_mae <= ACCEPT_RATIO)

    changed = np.abs(lut.astype(float) - raw.astype(float))
    log("Monotonic breakdown ...")
    conditions = test[FEATURES[:3]].drop_duplicates().to_numpy(dtype=float)
    sup = support_table(test)
    predictors = {}
    if not dry_run:
        predictors["extra_trees"] = lambda Z: model.tree.predict(Z).clip(*OD_RANGE)
        booster = lgb.Booster(model_file=str(LGB_MODEL))
        predictors["lightgbm"] = lambda Z: booster.predict(Z).clip(*OD_RANGE)
    predictors["hybrid"] = model.predict
    predictors["lut"] = lambda Z: table_predict(lut, TABLE_AXES, Z)
    monotonic = {k: monotonic_breakdown(f, conditions, OD_GRID, sup) for k, f in predictors.items()}

    result = {
        "seed": SEED,
        "fitted_rows": fitted_rows,
        "test_rows": int(len(test)),
        "test_conditions": int(len(conditions)),
        "table_shape": list(lut.shape),
        "table_axes": {k: {"start": float(v[0]), "stop": float(v[-1]), "points": int(len(v))}
                       for k, v in TABLE_AXES.items()},
        "table_axes_diameter_um": [float(v) for v in TABLE_AXES["diameter_um"]],
        "hybrid_holdout": {**hy, "regimes": regime_metrics(test, p_h)},
        "lut_holdout": {**lu, "regimes": regime_metrics(test, p_l)},
        "lut_raw_holdout": metrics(y, p_r),
        "ratio_rmse": ratio_rmse,
        "ratio_mae": ratio_mae,
        "accept_ratio": ACCEPT_RATIO,
        "accepted": accepted,
        "interp_vs_hybrid": _abs_stats(p_l, p_h),
        "raw_interp_vs_hybrid": _abs_stats(p_r, p_h),
        "isotonic_change": {
            "mean_abs": float(changed.mean()),
            "max_abs": float(changed.max()),
            "fraction_nodes_changed": float(np.mean(changed > 0)),
        },
        "monotonic": monotonic,
        "monotonic_notes": (
            "od_grid 0-8 step 0.05 on the holdout conditions; violation at tol t: "
            "pred[i+1] < pred[i] - t; in_support step: both grid points inside the condition's "
            "observed Measured-OD [min, max] (from holdout rows' measured_od). extra_trees = "
            "the hybrid's Extra Trees component (fit_extra_trees(train, SEED, 350), same as the "
            "V1 benchmark ET); all predictions clipped to [0, 8] except lut (table values)."
        ),
        "hybrid_blend_tree_weight": getattr(model, "blend_weight", None),
        "seconds": {
            "fit": t_fit - t0,
            "build_and_isotonic": t_build - t_fit,
            "total": time.perf_counter() - t0,
        },
    }
    if not dry_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            RESULTS_DIR / "lut_v1_eval_table.npz",
            raw=raw, true_od=lut, **{k: v for k, v in TABLE_AXES.items()},
        )
        out = RESULTS_DIR / "v1_lut_eval.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote {out}")
    return result


def _report(r: dict) -> str:
    h, l = r["hybrid_holdout"], r["lut_holdout"]
    lines = [
        f"hybrid holdout: RMSE {h['rmse']:.4f}  MAE {h['mae']:.4f}",
        f"LUT    holdout: RMSE {l['rmse']:.4f}  MAE {l['mae']:.4f}",
        f"ratio RMSE {r['ratio_rmse']:.4f}  ratio MAE {r['ratio_mae']:.4f}  (limit {r['accept_ratio']})",
        "interp_vs_hybrid: " + ", ".join(f"{k} {v:.4f}" for k, v in r["interp_vs_hybrid"].items()),
        "",
        f"{'model':<12}{'tol':>6}{'in_support':>12}{'out_of_sup':>12}{'all':>9}",
    ]
    fmt = lambda v: f"{v:>12.4f}" if v is not None else f"{'-':>12}"
    for name, m in r["monotonic"].items():
        for t in ("0", "0.01", "0.05"):
            row = m[t]
            lines.append(f"{name:<12}{t:>6}{fmt(row['in_support'])}{fmt(row['out_of_support'])}{row['all']:>9.4f}")
    lines.append("")
    lines.append(f"LUT ACCEPTED: {r['accepted']}")
    return "\n".join(lines)


def main() -> None:
    result = evaluate()
    log("")
    log(_report(result))


if __name__ == "__main__":
    main()
