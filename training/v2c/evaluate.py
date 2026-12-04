"""V2c metrics for one model on the 48 simulation hold-out runs, against criteria.json.

    python -m training.v2c.evaluate [--model-dir DIR] [--runs PATH] [--key KEY] [--partial] [--out PATH]

evaluate(model_dir, runs_path, key) returns a dict (model_dir None = shipped model; key default
measured_od_roi1mm, the primary extraction). Metrics, bins and the trusted-range rule are the V2b
ones (training.v2b.evaluate). The function scores any number of runs and labels "partial"; the
command line refuses fewer than 48 runs unless --partial. Results are written to
training/results/v2c/ only by main.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sprayod.engine import Corrector
from training.v2b.evaluate import _metrics, _predict, _rows, card_trusted, trusted_range, validate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2c" / "v2c_runs.json"
CRITERIA = Path(__file__).with_name("criteria.json")
OUT = ROOT / "training" / "results" / "v2c" / "v2c_eval.json"
N_FULL = 48


def evaluate(model_dir: Path | None, runs_path: Path = RUNS, key: str = "measured_od_roi1mm",
             criteria_path: Path = CRITERIA) -> dict:
    runs_path = Path(runs_path)
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    if not runs:
        raise SystemExit("no runs recorded")
    if any(r.get("set") != "V2c" for r in runs):
        raise SystemExit("runs file holds non-V2c runs")
    if any(key not in r for r in runs):
        raise SystemExit(f"every run needs {key}")
    validate_runs(runs)
    criteria = json.loads(Path(criteria_path).read_text(encoding="utf-8"))
    corr = Corrector(model_dir=model_dir)
    rows = _rows(runs, key)
    pred, oos = _predict(corr, runs, key)
    out = {
        "set": "V2c", "key": key, "partial": len(runs) < N_FULL, "runs": len(runs), "points": 8 * len(runs),
        "conditions": len({r["cond"] for r in runs}),
        "primary_rmse_max": criteria["primary_rmse_max"],
        "trusted_range_rule": "contiguous from the lowest bin; first failing or empty bin ends it",
        **_metrics(rows, pred, criteria),
        "no_correction": _metrics(rows, rows["meas"], criteria),
        "out_of_support_points": int(oos.sum()),
        "model_sha256": corr.model_sha256,
    }
    card_value = card_trusted(out["trusted_tau_meas_max"], criteria["tau_meas_bins"])
    if card_value is not None:
        out["card_trusted_tau_meas_max"] = card_value
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.v2c.evaluate")
    ap.add_argument("--model-dir", type=Path, default=None, help="model directory (default: shipped model)")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--key", default="measured_od_roi1mm")
    ap.add_argument("--partial", action="store_true", help="score fewer than 48 runs (labelled partial)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    out = evaluate(a.model_dir, a.runs, a.key)
    if out["partial"] and not a.partial:
        raise SystemExit(f"only {out['runs']} of {N_FULL} V2c runs recorded; refusing to write "
                         f"(use --partial for a labelled partial result)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    verdict = "PASS" if out["pass"] else "FAIL"
    print(f"V2c ({a.key}){' (PARTIAL)' if out['partial'] else ''}: {out['runs']} runs, {out['points']} points")
    print(f"RMSE {out['overall']['rmse']:.4f} (max {out['primary_rmse_max']:.4f}) -> {verdict}")
    print("RMSE by bin:", {k: (None if v["rmse"] is None else round(v["rmse"], 4)) for k, v in out["by_bin"].items()})
    print("trusted_tau_meas_max:", out["trusted_tau_meas_max"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
