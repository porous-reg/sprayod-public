"""V2b metrics: shipped A1 and the v1 model on the 48 off-grid web runs, against criteria.json.

    python -m training.v2b.evaluate [--partial] [--runs PATH] [--out PATH]

Writes training/results/v2b/v2b_eval.json. With fewer than 48 runs it refuses to score
unless --partial is given; then the result is labelled "partial": true.

Primary criterion: RMSE over all points <= criteria["primary_rmse_max"] (A1, V2 extraction).

Bins: criteria["tau_meas_bins"] edges on the MEASURED OD, half-open [lo, hi); the lowest bin
also takes values below its lower edge (noise, negative OD), the highest bin also takes values
at or above its upper edge.

Trusted range rule (criteria "trusted_range_rule": the highest bin with RMSE <= max):
walk the bins from the lowest one; the trusted range is the upper edge of the last bin of the
unbroken run of bins whose RMSE <= primary_rmse_max. The first bin that fails, or that has no
points, ends the run (contiguous from the lowest bin; a higher bin that happens to pass after
a failed one is NOT trusted). None if the lowest bin already fails. If every bin passes the
value is the top edge (8), which means no ceiling below 8.

Mass closure (report only): per condition (both ranges together) sum(corrected)/sum(true) - 1,
mean |.| and max |.| over conditions (training.a1.evaluate.mass_closure).

Card handling (criteria "trusted_none_rule" / "trusted_all_pass_rule"), output field
"card_trusted_tau_meas_max": trusted range None -> 0.0 (every tau_meas > 0 is flagged);
all bins pass (value 8, the top edge) -> field omitted (no card key); otherwise the value.

Input checks: measured OD (and true OD) must be finite; the runs must be unique
(condition, range) pairs, and a full set must be 24 conditions x ranges 1 and 2.

When every run has "measured_od_roi1mm", the same metrics are reported for that extraction
under "roi1mm". The primary result stays the V2-method extraction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sprayod.domain import FLAG_OUT_OF_SUPPORT, Condition
from sprayod.engine import Corrector
from training.a1.evaluate import mass_closure

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2b" / "v2b_runs.json"
CRITERIA = Path(__file__).with_name("criteria.json")
OUT = ROOT / "training" / "results" / "v2b" / "v2b_eval.json"
V1_MODEL = ROOT / "tests" / "data" / "v1_model"
N_FULL = 48


def _stats(err: np.ndarray) -> dict:
    if err.size == 0:
        return {"n": 0, "rmse": None}
    return {"n": int(err.size), "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "max_abs": float(np.max(np.abs(err)))}


def bin_index(meas: np.ndarray, edges: list[float]) -> np.ndarray:
    """Bin number 0..len(edges)-2 per value; below the first edge -> 0, at/above the last -> last."""
    return np.clip(np.searchsorted(np.asarray(edges, float), meas, side="right") - 1, 0, len(edges) - 2)


def trusted_range(bin_rmse: list, edges: list[float], rmse_max: float):
    """Upper edge of the contiguous-from-lowest run of bins with RMSE <= rmse_max (None if none)."""
    top = None
    for r, hi in zip(bin_rmse, edges[1:]):
        if r is None or r > rmse_max:
            break
        top = hi
    return top


def card_trusted(trusted, edges: list[float]):
    """Value for the model card key trusted_tau_meas_max, or None to omit the key."""
    if trusted is None:
        return 0.0
    if trusted >= edges[-1]:
        return None
    return float(trusted)


def validate_runs(runs: list[dict], keys: tuple[str, ...] = ("measured_od", "true_od", "measured_od_roi1mm")) -> None:
    for r in runs:
        for k in keys:
            if k in r and not np.all(np.isfinite(np.asarray(r[k], dtype=float))):
                raise SystemExit(f"non-finite value in {k} of run {r.get('cond')} range {r.get('range')}")
    pairs = [(r["cond"], r["range"]) for r in runs]
    if len(set(pairs)) != len(pairs):
        raise SystemExit("duplicate (condition, range) runs")
    if len(runs) == N_FULL:
        conds = {c for c, _ in pairs}
        if len(conds) != N_FULL // 2 or any({k for c2, k in pairs if c2 == c} != {1, 2} for c in conds):
            raise SystemExit(f"{N_FULL} runs must be {N_FULL // 2} unique conditions x ranges 1 and 2")


def _metrics(rows: dict, pred: np.ndarray, criteria: dict) -> dict:
    meas, true, cond = rows["meas"], rows["true"], rows["cond"]
    edges = criteria["tau_meas_bins"]
    err = pred - true
    b = bin_index(meas, edges)
    names = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    by_bin = {n: _stats(err[b == i]) for i, n in enumerate(names)}
    rmax = criteria["primary_rmse_max"]
    overall = _stats(err)
    return {
        "overall": overall, "pass": bool(overall["rmse"] <= rmax),
        "by_bin": by_bin,
        "trusted_tau_meas_max": trusted_range([by_bin[n]["rmse"] for n in names], edges, rmax),
        "by_range": {f"range{k}": _stats(err[rows["range"] == k]) for k in (1, 2)},
        "mass_closure": mass_closure(pred, true, cond),
    }


def _predict(corr: Corrector, runs: list[dict], key: str):
    preds, oos = [], []
    for r in runs:
        cond = Condition(r["half_angle_deg"], r["f_stop"], r["diameter_um"])
        res = corr.correct(np.asarray(r[key], dtype=np.float64), cond)
        preds.extend(float(v) for v in res.tau_true)
        oos.extend(bool(f & FLAG_OUT_OF_SUPPORT) for f in res.flags)
    return np.array(preds), np.array(oos)


def _rows(runs: list[dict], key: str) -> dict:
    return {
        "meas": np.array([v for r in runs for v in r[key]], float),
        "true": np.array([v for r in runs for v in r["true_od"]], float),
        "cond": np.array([r["cond"] for r in runs for _ in r["true_od"]]),
        "range": np.array([r["range"] for r in runs for _ in r["true_od"]]),
    }


def _one_extraction(runs: list[dict], key: str, a1: Corrector, v1: Corrector, criteria: dict) -> dict:
    rows = _rows(runs, key)
    p_a1, oos = _predict(a1, runs, key)
    p_v1, oos_v1 = _predict(v1, runs, key)
    return {
        "a1": _metrics(rows, p_a1, criteria), "v1": _metrics(rows, p_v1, criteria),
        "no_correction": _metrics(rows, rows["meas"], criteria),
        "a1_out_of_support_points": int(oos.sum()), "v1_out_of_support_points": int(oos_v1.sum()),
    }


def evaluate(runs_path: Path = RUNS, criteria_path: Path = CRITERIA, partial: bool = False,
             v1_dir: Path = V1_MODEL) -> dict:
    runs = json.loads(Path(runs_path).read_text(encoding="utf-8")) if Path(runs_path).exists() else []
    if len(runs) < N_FULL and not partial:
        raise SystemExit(f"only {len(runs)} of {N_FULL} V2b runs recorded; refusing to score "
                         f"(use --partial for a labelled partial result)")
    if not runs:
        raise SystemExit("no runs recorded")
    validate_runs(runs)
    criteria = json.loads(Path(criteria_path).read_text(encoding="utf-8"))
    a1, v1 = Corrector(), Corrector(model_dir=v1_dir)
    out = {
        "partial": len(runs) < N_FULL, "runs": len(runs), "points": 8 * len(runs),
        "conditions": len({r["cond"] for r in runs}),
        "primary_rmse_max": criteria["primary_rmse_max"],
        "trusted_range_rule": "contiguous from the lowest bin; first failing or empty bin ends it",
        **_one_extraction(runs, "measured_od", a1, v1, criteria),
        "model_sha256": a1.model_sha256,
    }
    out["pass"] = out["a1"]["pass"]
    out["trusted_tau_meas_max"] = out["a1"]["trusted_tau_meas_max"]
    card_value = card_trusted(out["trusted_tau_meas_max"], criteria["tau_meas_bins"])
    if card_value is not None:
        out["card_trusted_tau_meas_max"] = card_value
    out["roi1mm"] = (_one_extraction(runs, "measured_od_roi1mm", a1, v1, criteria)
                     if all("measured_od_roi1mm" in r for r in runs) else None)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.v2b.evaluate")
    ap.add_argument("--partial", action="store_true", help="score fewer than 48 runs (result is labelled partial)")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    out = evaluate(a.runs, partial=a.partial)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tag = " (PARTIAL)" if out["partial"] else ""
    print(f"V2b{tag}: {out['runs']} runs, {out['points']} points")
    verdict = "PASS" if out["pass"] else "FAIL"
    print(f"A1 RMSE {out['a1']['overall']['rmse']:.4f} (max {out['primary_rmse_max']:.4f}) -> {verdict}")
    print(f"v1 RMSE {out['v1']['overall']['rmse']:.4f}; no correction {out['no_correction']['overall']['rmse']:.4f}")
    print("A1 RMSE by measured-tau bin:",
          {k: (None if v["rmse"] is None else round(v["rmse"], 4)) for k, v in out["a1"]["by_bin"].items()})
    print("trusted_tau_meas_max:", out["trusted_tau_meas_max"])
    mc = out["a1"]["mass_closure"]
    print(f"mass closure A1: mean|.| {mc['mean_abs']:.3f}, max|.| {mc['max_abs']:.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
