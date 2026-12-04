"""A2 selection harness: score a model on the selection sets V2 and V2b ONLY.

    python -m training.a2.select [--model PATH] [--against PATH]

The hold-outs V2c and V2d never enter selection or training: any runs file under
training/results/v2c/ or training/results/v2d/ (or a folder named v2c / v2d), or any run record with
"set": "V2c" or "V2d", raises ValueError. Both sets use "measured_od" (60 % ROI; V2 has no
1 mm ROI), so they are comparable. Bins are the V2b criteria edges on the measured OD.
Writes nothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sprayod.engine import Corrector
from training.v2b.evaluate import CRITERIA, _metrics, _predict, _rows

ROOT = Path(__file__).resolve().parents[2]
RUNS_V2 = ROOT / "training" / "results" / "v2" / "v2_runs.json"
RUNS_V2B = ROOT / "training" / "results" / "v2b" / "v2b_runs.json"
V2C_DIR = (ROOT / "training" / "results" / "v2c").resolve()
V2D_DIR = (ROOT / "training" / "results" / "v2d").resolve()
SEALED = {"v2c": V2C_DIR, "v2d": V2D_DIR}  # sealed hold-out sets (V2d: shipped-model verdict, spec addendum 3)
KEY = "measured_od"


def _load(path: Path) -> list[dict]:
    p = Path(path).resolve()
    for name, sealed in SEALED.items():
        if p == sealed or sealed in p.parents or name in {x.lower() for x in p.parent.parts[-1:]}:
            raise ValueError(f"{name[:2].upper() + name[2:]} is a sealed hold-out and cannot be used: {path}")
    runs = json.loads(p.read_text(encoding="utf-8"))
    for name in SEALED:
        if any(str(r.get("set", "")).lower() == name for r in runs):
            raise ValueError(f"runs file contains {name[:2].upper() + name[2:]} records; refusing: {path}")
    return runs


def _score(rows: dict, pred: np.ndarray, criteria: dict) -> dict:
    m = _metrics(rows, pred, criteria)
    return {"rmse": m["overall"]["rmse"], "n": m["overall"]["n"], "by_bin": m["by_bin"]}


def score_selection(model_dir: Path | None, runs_v2: Path = RUNS_V2, runs_v2b: Path = RUNS_V2B) -> dict:
    sets = {"v2": _load(runs_v2), "v2b": _load(runs_v2b)}
    criteria = json.loads(CRITERIA.read_text(encoding="utf-8"))
    corr = Corrector(model_dir=model_dir)
    out, rows_all, pred_all = {}, [], []
    for name, runs in sets.items():
        rows = _rows(runs, KEY)
        pred, _ = _predict(corr, runs, KEY)
        out[name] = _score(rows, pred, criteria)
        rows_all.append(rows)
        pred_all.append(pred)
    pooled_rows = {
        "meas": np.concatenate([r["meas"] for r in rows_all]),
        "true": np.concatenate([r["true"] for r in rows_all]),
        # condition ids are only unique within a set; prefix them for mass closure
        "cond": np.concatenate([[f"{n}:{c}" for c in r["cond"]] for n, r in zip(sets, rows_all)]),
        "range": np.concatenate([r["range"] for r in rows_all]),
    }
    p = _score(pooled_rows, np.concatenate(pred_all), criteria)
    out["pooled"] = {"rmse": p["rmse"], "n": p["n"], "by_bin": p["by_bin"]}
    return out


def compare(a: Path | None, b: Path | None, **kw) -> dict:
    ra, rb = score_selection(a, **kw), score_selection(b, **kw)
    diff = rb["pooled"]["rmse"] - ra["pooled"]["rmse"]
    return {"a": ra["pooled"]["rmse"], "b": rb["pooled"]["rmse"], "diff": diff,
            "better": bool(diff < 0), "scores_a": ra, "scores_b": rb}


def _fmt(x) -> str:
    return "   n/a" if x is None else f"{x:6.4f}"


def _print(label: str, s: dict) -> None:
    print(f"{label}: V2 {_fmt(s['v2']['rmse'])}  V2b {_fmt(s['v2b']['rmse'])}  pooled {_fmt(s['pooled']['rmse'])}")
    for b, st in s["pooled"]["by_bin"].items():
        print(f"   bin {b:>5}: n={st['n']:4d} rmse {_fmt(st['rmse'])}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.select")
    ap.add_argument("--model", type=Path, default=None, help="model dir (default: shipped model)")
    ap.add_argument("--against", type=Path, default=None, help="second model dir to compare with --model")
    a = ap.parse_args(argv)
    if a.against is None:
        _print(str(a.model or "shipped"), score_selection(a.model))
        return
    c = compare(a.model, a.against)
    _print(f"A = {a.model or 'shipped'}", c["scores_a"])
    _print(f"B = {a.against}", c["scores_b"])
    print(f"pooled RMSE diff (B - A) = {c['diff']:+.4f} -> B better: {c['better']}")


if __name__ == "__main__":
    main()
