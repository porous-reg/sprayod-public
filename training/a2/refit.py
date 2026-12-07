"""Offline refit of the S1-type ET residual model on the merged A2 training frame (Task 8a).

    python -m training.a2.refit --batch k [--include-selection | --no-include-selection] [--cv-only]

Active learning (AL) adds web runs in batches; after each batch the ET model (the one export_s1
ships, SPECS["C_add"]) is refit on the larger training set. This module only does the offline
part: no web, no shipping, nothing under src/sprayod is written.

  fit_frame(include_selection)   merge.training_frame reduced to the 5 training-CSV columns
  merged(include_selection)      the same frame plus a parallel "source" array (csv / AL / V2 / V2b)
  cv_splits / grouped_cv_et      condition-grouped, angle-stratified K-fold CV (training.data.cv_folds)
                                 of the export_s1 ET candidate; RMSE overall and by tau_meas bin,
                                 also restricted to training-CSV rows (comparable before / after AL)
  export(frame, out)             fit on all rows, write an S1-axes table (export_s1.fit_table /
                                 write_model / s1_card) with the extra card fields "training_rows",
                                 "al_batches", "include_selection"

CLI: batch 0 defaults to the training CSV only (include_selection False), later batches to True.
Output tables go to training/results/a2/al_models/batch{k}/ (git-ignored); the CV numbers go to
training/results/a2/al_refit_batch{k}.json, one entry per include_selection setting. V2c and G data
are never read (merge refuses V2c). If v2_runs_roi1mm.json is missing, V2 rows use the 60 % ROI
and merge warns; that is expected until V2 is re-extracted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.a2 import export_s1, merge
from training.a2.export_s1 import RES, node_ratios_for, s1_card, table_nodes, write_model
from sklearn.model_selection import StratifiedGroupKFold

from training.data import FEATURES, SEED, TARGET, _condition_ids
from training.experiments.physics_residual import COND, OD_RANGE, SPECS, TARGETS, _arrays, _fit_et, load_ratios, log
from training.export_a1 import N_ESTIMATORS
from training.lut import TABLE_AXES_S1

CSV_COLUMNS = [*FEATURES, TARGET]
AL_MODELS = RES / "al_models"
BINS = (("0-1", -np.inf, 1.0), ("1-2", 1.0, 2.0), ("2-4", 2.0, 4.0), ("4-6", 4.0, 6.0), ("6-8.5", 6.0, np.inf))


def batch_dir(batch: int) -> Path:
    return AL_MODELS / f"batch{batch}"


def merged(include_selection: bool = True, csv_fixes: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """(5-column frame, source array) from merge.training_frame; rows are in merge order."""
    full = merge.training_frame(include_selection, csv_fixes=csv_fixes)
    return full[CSV_COLUMNS].reset_index(drop=True), full["source"].to_numpy()


def fit_frame(include_selection: bool = True) -> pd.DataFrame:
    return merged(include_selection)[0]


def cv_splits(frame: pd.DataFrame, n_splits: int = 5, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Condition-grouped, angle-stratified folds; a (HA, N_eq, d) condition is never split.

    Same recipe as training.data.cv_folds, but the stratification label is the half-angle rounded to
    5 deg: AL and V2/V2b rows have off-grid (continuous) angles that StratifiedGroupKFold rejects as
    labels. For the training CSV alone (angles on the 5 deg grid) the folds equal cv_folds exactly.
    """
    ha = frame[FEATURES[0]].to_numpy(float)
    label = np.round(ha / 5.0).astype(int)
    groups = _condition_ids(frame)
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(frame, label, groups)]


def _keys(df: pd.DataFrame) -> set[tuple]:
    return {tuple(np.round(r, 6)) for r in df[COND].to_numpy(float)}


def ratios_for_frame(frame: pd.DataFrame, workers: int = 12) -> pd.DataFrame:
    """Nunes R (COND + "R") for every condition of ``frame``: the grid csv, else computed (cached in S1_NODE_CSV)."""
    grid = load_ratios()
    have = _keys(grid)
    missing = [tuple(c) for c in frame[COND].drop_duplicates().to_numpy(float) if tuple(np.round(c, 6)) not in have]
    if not missing:
        return grid
    extra = node_ratios_for([(float(h), float(f), float(d)) for h, f, d in missing], workers)
    return pd.concat([extra, grid], ignore_index=True)  # grid last: its values win, as in export_s1


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else float("nan")


def _summary(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    y, m = frame[TARGET].to_numpy(float), frame[FEATURES[3]].to_numpy(float)
    by_bin = {}
    for name, lo, hi in BINS:
        sel = (m >= lo) & (m < hi)
        by_bin[name] = {"rmse": _rmse(y[sel], pred[sel]), "n": int(sel.sum())}
    return {"n_rows": int(len(frame)), "n_conditions": int(frame[COND].drop_duplicates().shape[0]),
            "overall": {"rmse": _rmse(y, pred), "n": int(len(y))}, "by_bin": by_bin}


def grouped_cv_et(frame: pd.DataFrame, source: np.ndarray | None = None, n_splits: int = 5, seed: int = SEED,
                  ratios: pd.DataFrame | None = None, n_estimators: int = N_ESTIMATORS) -> dict:
    """Grouped K-fold CV of the export_s1 ET candidate (C_add): pooled out-of-fold RMSE, clipped to [0, 8].

    Bins are on tau_meas (measured_od). With ``source`` also the same numbers for rows whose source is
    "csv" (key "csv_only"); the model is still trained on all training folds of the full frame.
    """
    t0 = time.perf_counter()
    frame = frame.reset_index(drop=True)
    ratios = ratios_for_frame(frame) if ratios is None else ratios
    spec = SPECS["C_add"]
    X, y, Z, naive = _arrays(frame, ratios, spec)
    tgt = TARGETS[spec.et_target]
    t = tgt.encode(y, X[:, 3], naive)
    pred = np.empty(len(frame))
    for k, (tr, va) in enumerate(cv_splits(frame, n_splits, seed), start=1):
        et = _fit_et(Z[tr], t[tr], seed + k, n_estimators)  # same per-fold seeds as fit_et_candidate
        pred[va] = tgt.decode(et.predict(Z[va]), X[va, 3], naive[va]).clip(*OD_RANGE)
    out = _summary(frame, pred)
    if source is not None:
        csv = np.asarray(source) == "csv"
        out["csv_only"] = _summary(frame[csv].reset_index(drop=True), pred[csv])
    out.update({"n_splits": n_splits, "seed": seed, "n_estimators": n_estimators,
                "seconds": time.perf_counter() - t0})
    return out


def export(frame: pd.DataFrame, out: Path, axes: dict = TABLE_AXES_S1, n_estimators: int = N_ESTIMATORS,
           ratios: pd.DataFrame | None = None, batch: int | None = None, include_selection: bool | None = None,
           workers: int = 12) -> dict:
    """Fit on all rows of ``frame``, write lut.npz + model_card.json into ``out``; returns the card."""
    frame = frame.reset_index(drop=True)
    if ratios is None:
        ratios = pd.concat([node_ratios_for(table_nodes(axes), workers), ratios_for_frame(frame, workers)],
                           ignore_index=True)
    table = export_s1.fit_table(frame, ratios, axes, n_estimators, cv=False)  # CV is grouped_cv_et's job
    if not np.all(np.isfinite(table)):
        raise RuntimeError("non-finite table")
    base = json.loads(export_s1.A1_BASE_CARD.read_text(encoding="utf-8"))
    if base.get("engine") != "a1_resid_nunes":
        raise RuntimeError(f"A1 base card engine {base.get('engine')!r} is not a1_resid_nunes")
    card = s1_card(base, table, axes)
    card.update({"table": "S1", "training_rows": int(len(frame)), "al_batches": batch,
                 "include_selection": include_selection})
    write_model(Path(out), table, axes, card)
    return card


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.refit")
    ap.add_argument("--batch", type=int, required=True, help="AL batch number k (0 = before AL)")
    ap.add_argument("--include-selection", action=argparse.BooleanOptionalAction, default=None,
                    help="add V2 and V2b rows (default: yes for k > 0, no for k = 0)")
    ap.add_argument("--cv-only", action="store_true", help="grouped CV only, no export")
    ap.add_argument("--out", type=Path, default=None, help="export folder (default al_models/batch{k})")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    sel = a.batch > 0 if a.include_selection is None else a.include_selection
    frame, source = merged(sel)
    log(f"batch {a.batch}: {len(frame)} rows, {frame[COND].drop_duplicates().shape[0]} conditions, "
        f"include_selection={sel}")
    cv = grouped_cv_et(frame, source, ratios=ratios_for_frame(frame, a.workers))
    log(f"grouped CV RMSE {cv['overall']['rmse']:.4f} (csv rows only {cv['csv_only']['overall']['rmse']:.4f}), "
        f"{cv['seconds']:.0f} s")
    path = RES / f"al_refit_batch{a.batch}.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["batch"] = a.batch
    doc["with_selection" if sel else "no_selection"] = cv
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if not a.cv_only:
        out = a.out or batch_dir(a.batch)
        export(frame, out, batch=a.batch, include_selection=sel, workers=a.workers)
        log(f"table written to {out}")


if __name__ == "__main__":
    main()
