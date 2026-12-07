"""Training frame for A2 refits: training CSV + AL runs (+ V2, V2b selection runs).

    training_frame(include_selection: bool) -> DataFrame

Columns: the training CSV columns (diffuser_half_angle_deg, f_stop, droplet_diameter_um, true_od,
measured_od), then "source" (csv / AL / V2 / V2b) and "extraction" (csv / roi1mm / 60pct). The
CSV rows come first and are unchanged. AL and V2b rows use measured_od_roi1mm. V2 rows use
v2_runs_roi1mm.json (V2 re-extracted with the 1 mm ROI) when it exists; otherwise v2_runs.json
measured_od (60 % ROI), flagged extraction="60pct", with a warning. V2c and V2d (hold-out) data
are never read: a runs file under training/results/v2c/ or training/results/v2d/, or any record
with "set": "V2c" or "V2d", raises ValueError. The G data are never read. A missing AL runs file adds no rows.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from training.a2.select import _load  # V2c / V2d guard (path and record "set")
from training.data import load_dataset

ROOT = Path(__file__).resolve().parents[2]
RUNS_AL = ROOT / "training" / "results" / "a2" / "al_runs.json"
RUNS_V2 = ROOT / "training" / "results" / "v2" / "v2_runs.json"
RUNS_V2_ROI = ROOT / "training" / "results" / "v2" / "v2_runs_roi1mm.json"
RUNS_V2B = ROOT / "training" / "results" / "v2b" / "v2b_runs.json"
ROI, PCT60 = "measured_od_roi1mm", "measured_od"


def _rows(runs: list[dict], key: str, source: str, extraction: str, columns: list[str]) -> pd.DataFrame:
    recs = []
    for r in runs:
        if key not in r:
            raise ValueError(f"{source} run {r.get('cond')} Range{r.get('range')} has no {key}")
        for t, m in zip(r["true_od"], r[key]):
            recs.append({columns[0]: r["half_angle_deg"], columns[1]: r["f_stop"], columns[2]: r["diameter_um"],
                         columns[3]: t, columns[4]: m, "source": source, "extraction": extraction})
    return pd.DataFrame(recs, columns=columns + ["source", "extraction"])


RUNS_FIX = ROOT / "training" / "results" / "check_20261204" / "runs.json"


def apply_csv_fixes(base: pd.DataFrame, runs_path: Path = RUNS_FIX) -> pd.DataFrame:
    """Replace the measured OD of the bad CSV run ID 470 (HA 0 / N 5.0 / d 15.81 um / Range1).

    The training CSV (read-only) holds about half the true value for these 8 rows. Sim 470 itself is
    correct: its image, re-extracted on 2026-12-04 with the 1 mm ROI (record cond "F470"), gives values
    between its N-neighbours. Rows keep their order; "extraction" becomes "fix470_roi1mm".
    """
    rec = [r for r in json.loads(Path(runs_path).read_text(encoding="utf-8")) if r["cond"] == "F470"]
    if len(rec) != 1:
        raise ValueError("F470 record missing or duplicated in " + str(runs_path))
    fix = dict(zip(rec[0]["true_od"], rec[0]["measured_od_roi1mm"]))
    out = base.copy()
    c = out.columns
    sel = ((out[c[0]] == 0) & (out[c[1]] == 5.0) & ((out[c[2]] - 15.81).abs() < 0.01)
           & out[c[3]].isin(list(fix)))
    if int(sel.sum()) != 8:
        raise ValueError(f"expected 8 ID 470 rows, found {int(sel.sum())}")
    out.loc[sel, c[4]] = out.loc[sel, c[3]].map(fix)
    out.loc[sel, "extraction"] = "fix470_roi1mm"
    return out


def training_frame(include_selection: bool = False, csv_fixes: bool = False) -> pd.DataFrame:
    base = load_dataset()
    cols = list(base.columns)
    parts = [base.assign(source="csv", extraction="csv")]
    if csv_fixes:
        parts[0] = apply_csv_fixes(parts[0])
    if Path(RUNS_AL).exists():
        parts.append(_rows(_load(RUNS_AL), ROI, "AL", "roi1mm", cols))
    if include_selection:
        if Path(RUNS_V2_ROI).exists():
            parts.append(_rows(_load(RUNS_V2_ROI), ROI, "V2", "roi1mm", cols))
        else:
            warnings.warn(f"{RUNS_V2_ROI} is missing: V2 rows use measured_od (60 % ROI, extraction='60pct'), "
                          "not the 1 mm ROI of the other sets", UserWarning, stacklevel=2)
            parts.append(_rows(_load(RUNS_V2), PCT60, "V2", "60pct", cols))
        parts.append(_rows(_load(RUNS_V2B), ROI, "V2b", "roi1mm", cols))
    return pd.concat(parts, ignore_index=True)
