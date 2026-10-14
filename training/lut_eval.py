"""V1 LUT evaluation: hybrid (fit on V1 train only) vs its 4-D lookup table on the V1 holdout.

Run from the repo root:  python -m training.lut_eval
Writes training/results/v1_lut_eval.json and training/results/lut_v1_eval_table.npz.

Leakage rule: the table is built from the hybrid fitted on the 11,416 V1 train
rows only. The holdout rows enter only as evaluation targets and, for the
monotonic breakdown, as the source of each holdout condition's observed
Measured-OD range (inputs only, no True OD).
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from training.data import FEATURES, SEED, TARGET, load_dataset, split_conditions
from training.hybrid import fit_hybrid
from training.lut import (
    DEFAULT_MONOTONE,
    TABLE_AXES,
    TABLE_AXES_TAU002,
    build_table,
    make_monotone,
    support_mask,
    support_table,
    table_predict,
)
from training.metrics import metrics, regime_metrics

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LGB_MODEL = RESULTS_DIR / "lightgbm_v1_model.txt"
OD_GRID = np.arange(0, 8.0001, 0.05)
OD_RANGE = (0.0, 8.0)
TOLS = (0.0, 0.01, 0.05)
ACCEPT_RATIO = 1.025  # RMSE and MAE ratio limit vs hybrid (user decision 2026-10-15; was 1.02)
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


VARIANTS = {
    # name: (axes, monotone method)
    "support_isotonic_tau001": (TABLE_AXES, "support_isotonic"),        # default (accepted)
    "full_isotonic_tau001": (TABLE_AXES, "full_isotonic"),
    "support_isotonic_tau002": (TABLE_AXES_TAU002, "support_isotonic"),
    "full_isotonic_tau002": (TABLE_AXES_TAU002, "full_isotonic"),      # original A1 table
}
DEFAULT_VARIANT = "support_isotonic_tau001"
assert VARIANTS[DEFAULT_VARIANT] == (TABLE_AXES, DEFAULT_MONOTONE)


def _npz_bytes(table: np.ndarray, axes: dict) -> int:
    buf = io.BytesIO()
    np.savez_compressed(buf, true_od=table.astype(np.float32), **dict(axes))
    return buf.getbuffer().nbytes


def _variant_block(axes, method, raw, lut, test, X, y, p_h, hy, conditions, sup_test) -> dict:
    p_l = table_predict(lut, axes, X)
    lu = metrics(y, p_l)
    regimes = regime_metrics(test, p_l)
    changed = np.abs(lut.astype(float) - raw.astype(float))
    ratio_rmse, ratio_mae = lu["rmse"] / hy["rmse"], lu["mae"] / hy["mae"]
    return {
        "axes_tau_points": int(len(axes["tau_meas"])),
        "monotone_method": method,
        "table_shape": list(lut.shape),
        "lut_holdout": {**lu, "regimes": regimes},
        "lut_raw_holdout": metrics(y, table_predict(raw, axes, X)),
        "ratio_rmse": ratio_rmse,
        "ratio_mae": ratio_mae,
        "accepted": bool(ratio_rmse <= ACCEPT_RATIO and ratio_mae <= ACCEPT_RATIO),
        "interp_vs_hybrid": _abs_stats(p_l, p_h),
        "monotone_change": {
            "mean_abs": float(changed.mean()),
            "max_abs": float(changed.max()),
            "fraction_nodes_changed": float(np.mean(changed > 0)),
        },
        "angle_5_rmse": regimes["angle_5"]["rmse"],
        "monotonic": monotonic_breakdown(lambda Z: table_predict(lut, axes, Z), conditions, OD_GRID, sup_test),
        "npz_compressed_bytes": _npz_bytes(lut, axes),
    }


def evaluate(dry_run: bool = False, variants: tuple[str, ...] | None = None,
             primary: str | None = None) -> dict:
    """Fit hybrid on V1 train, build + monotone tables, evaluate on V1 holdout.

    ``variants``: names from VARIANTS (default: the primary variant only).
    ``primary`` (default: ``DEFAULT_VARIANT``) fills the top-level
    ``lut_holdout`` / ``ratio_*`` / ``accepted`` / ``monotonic["lut"]`` keys.
    ``dry_run`` skips the Extra Trees / LightGBM monotonic rows and writes no files.
    """
    t0 = time.perf_counter()
    df = load_dataset()
    train, test = split_conditions(df)
    log(f"V1 split: train {len(train)} rows, test {len(test)} rows")
    primary = primary or DEFAULT_VARIANT
    names = list(variants) if variants else [primary]
    if primary not in names:
        names.insert(0, primary)

    log("Fitting hybrid on V1 train only ...")
    model = fit_hybrid(train, SEED, log=log)
    fitted_rows = int(len(train))
    t_fit = time.perf_counter()

    X = test[FEATURES].to_numpy(dtype=float)
    y = test[TARGET].to_numpy(dtype=float)
    p_h = np.asarray(model.predict(X), dtype=float)
    hy = metrics(y, p_h)
    conditions = test[FEATURES[:3]].drop_duplicates().to_numpy(dtype=float)
    sup_test = support_table(test)      # holdout measured_od ranges, for the monotonic split only
    sup_all = support_table(df)         # 840 conditions, measured_od only (as the model card)

    raws: dict[int, np.ndarray] = {}
    tables: dict[str, np.ndarray] = {}
    blocks: dict[str, dict] = {}

    def run(name: str) -> None:
        axes, method = VARIANTS[name]
        key = len(axes["tau_meas"])
        if key not in raws:
            log(f"Building raw table ({key} tau points) ...")
            raws[key] = build_table(model.predict, axes, batch=BUILD_BATCH)
        log(f"Variant {name} ...")
        tables[name] = make_monotone(raws[key], axes, sup_all, method=method)
        blocks[name] = _variant_block(axes, method, raws[key], tables[name],
                                      test, X, y, p_h, hy, conditions, sup_test)

    for name in names:
        run(name)
    t_build = time.perf_counter()

    log("Monotonic breakdown (reference models) ...")
    predictors = {}
    if not dry_run:
        predictors["extra_trees"] = lambda Z: model.tree.predict(Z).clip(*OD_RANGE)
        booster = lgb.Booster(model_file=str(LGB_MODEL))
        predictors["lightgbm"] = lambda Z: booster.predict(Z).clip(*OD_RANGE)
    predictors["hybrid"] = model.predict
    monotonic = {k: monotonic_breakdown(f, conditions, OD_GRID, sup_test) for k, f in predictors.items()}
    monotonic["lut"] = blocks[primary]["monotonic"]

    p = blocks[primary]
    axes_p = VARIANTS[primary][0]
    result = {
        "seed": SEED,
        "fitted_rows": fitted_rows,
        "test_rows": int(len(test)),
        "test_conditions": int(len(conditions)),
        "primary_variant": primary,
        "table_shape": p["table_shape"],
        "table_axes": {k: {"start": float(v[0]), "stop": float(v[-1]), "points": int(len(v))}
                       for k, v in axes_p.items()},
        "table_axes_diameter_um": [float(v) for v in TABLE_AXES["diameter_um"]],
        "hybrid_holdout": {**hy, "regimes": regime_metrics(test, p_h)},
        "lut_holdout": p["lut_holdout"],
        "lut_raw_holdout": p["lut_raw_holdout"],
        "ratio_rmse": p["ratio_rmse"],
        "ratio_mae": p["ratio_mae"],
        "accept_ratio": ACCEPT_RATIO,
        "accepted": p["accepted"],
        "interp_vs_hybrid": p["interp_vs_hybrid"],
        "isotonic_change": p["monotone_change"],
        "monotonic": monotonic,
        "variants": blocks,
        "notes": (
            "Monotonic: od_grid 0-8 step 0.05 on the holdout conditions; violation at tol t: "
            "pred[i+1] < pred[i] - t; in_support step: both grid points inside the condition's "
            "observed Measured-OD [min, max] (holdout rows' measured_od). extra_trees = the hybrid's "
            "Extra Trees component (fit_extra_trees(train, SEED, 350), same as the V1 benchmark ET); "
            "predictions clipped to [0, 8] except tables. support_isotonic node support: measured_od "
            "min/max of all 840 conditions (inputs only, no True OD), Delaunay-linear over normalized "
            "(half, f_stop, log d), nearest fallback, widened by 0.25."
        ),
        "hybrid_blend_tree_weight": getattr(model, "blend_weight", None),
        "seconds": {
            "fit": t_fit - t0,
            "build_and_monotone": t_build - t_fit,
            "total": time.perf_counter() - t0,
        },
    }
    if not dry_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            RESULTS_DIR / "lut_v1_eval_table.npz",
            hybrid_holdout_pred=p_h,
            **{f"raw_tau{k}": v for k, v in raws.items()},
            **{f"true_od_{n}": t for n, t in tables.items()},
        )
        out = RESULTS_DIR / "v1_lut_eval.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote {out}")
    return result


def _report(r: dict) -> str:
    h = r["hybrid_holdout"]
    lines = [f"hybrid holdout: RMSE {h['rmse']:.4f}  MAE {h['mae']:.4f}", "",
             f"{'variant':<26}{'RMSE':>8}{'MAE':>8}{'rRMSE':>8}{'rMAE':>8}{'acc':>6}"
             f"{'int_mean':>9}{'int_max':>8}{'chg':>7}{'5deg':>8}{'mono_in':>8}{'MB':>7}"]
    for n, b in r["variants"].items():
        l = b["lut_holdout"]
        lines.append(
            f"{n:<26}{l['rmse']:>8.4f}{l['mae']:>8.4f}{b['ratio_rmse']:>8.4f}{b['ratio_mae']:>8.4f}"
            f"{str(b['accepted']):>6}{b['interp_vs_hybrid']['mean_abs']:>9.4f}"
            f"{b['interp_vs_hybrid']['max_abs']:>8.4f}{b['monotone_change']['fraction_nodes_changed']:>7.3f}"
            f"{b['angle_5_rmse']:>8.4f}{b['monotonic']['0']['in_support']:>8.4f}"
            f"{b['npz_compressed_bytes'] / 1e6:>7.2f}"
        )
    lines += ["", f"{'model':<12}{'tol':>6}{'in_support':>12}{'out_of_sup':>12}{'all':>9}"]
    fmt = lambda v: f"{v:>12.4f}" if v is not None else f"{'-':>12}"
    for name, m in r["monotonic"].items():
        for t in ("0", "0.01", "0.05"):
            row = m[t]
            lines.append(f"{name:<12}{t:>6}{fmt(row['in_support'])}{fmt(row['out_of_support'])}{row['all']:>9.4f}")
    lines.append("")
    lines.append(f"primary variant: {r['primary_variant']}")
    lines.append(f"LUT ACCEPTED: {r['accepted']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="V1 LUT evaluation")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                    help="variants to evaluate (default: the primary variant only)")
    ap.add_argument("--primary", choices=list(VARIANTS), help="variant for the top-level keys")
    args = ap.parse_args(argv)
    result = evaluate(variants=tuple(args.variants) if args.variants else None, primary=args.primary)
    log("")
    log(_report(result))


if __name__ == "__main__":
    main()
