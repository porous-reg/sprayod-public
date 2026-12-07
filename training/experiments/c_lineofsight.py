"""C: line-of-sight structure test (Monte Carlo), scoring (2026-12-07).

    python -m training.experiments.c_lineofsight

Design: docs/superpowers/specs/2026-12-07-c-lineofsight-mc-design.md (section 8 = run realisation, approved
by the user 2026-12-07). Input: training/results/experiments/c_lineofsight_runs.json (website extraction,
sims 2851-2904, names VALC_<cfg>_<cond>_Range<r>). Output: training/results/experiments/c_lineofsight.json.
Report only: no pass/fail on the paper's claims; not used for training, model choice or the trusted range.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sprayod.domain import Condition
from sprayod.engine import Corrector

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "experiments" / "c_lineofsight_runs.json"
OUT = ROOT / "training" / "results" / "experiments" / "c_lineofsight.json"
COND = {"P": (4.6, 4.8, 11.35), "M": (15.0, 3.0, 6.287), "H": (25.0, 6.0, 3.4)}
VARIANTS = ("R5", "T1", "T2", "T3", "S1", "S2", "G1")
MATERIAL_TAU = 0.10   # V2d MAE of the model
MATERIAL_NOISE = 3.0  # x noise floor
KEYS = {"primary_1mm": "measured_od_roi1mm", "secondary_60pct": "measured_od"}


def true_levels(r: int) -> np.ndarray:
    return np.arange(8) * 0.5 + (0.5 if r == 1 else 4.5)


def main() -> int:
    runs = {x["name"]: x for x in json.loads(RUNS.read_text(encoding="utf-8"))["runs"]}
    corr = Corrector()
    out = {"design": "docs/superpowers/specs/2026-12-07-c-lineofsight-mc-design.md",
           "model_sha256": corr.model_sha256, "rule": {"material_tau": MATERIAL_TAU, "material_noise_x": MATERIAL_NOISE},
           "results": {}}
    for roi, key in KEYS.items():
        res = {}
        for c, (ha, n, d) in COND.items():
            cond = Condition(ha, n, d)
            for r in (1, 2):
                g = lambda cfg: np.asarray(runs[f"VALC_{cfg}_{c}_Range{r}"][key], float)
                corr_t = lambda m: np.asarray(corr.correct(m, cond).tau_true, float)
                ra, rb = g("Ra"), g("Rb")
                ref = (ra + rb) / 2
                noise = np.abs(ra - rb)
                noise_true = np.abs(corr_t(ra) - corr_t(rb))
                ref_true = corr_t(ref)
                row = {"tau_true": true_levels(r).tolist(), "R_meas": ref.tolist(),
                       "noise_meas_mean": float(noise.mean()), "noise_true_mean": float(noise_true.mean()),
                       "R_corrected_rmse": float(np.sqrt(np.mean((ref_true - true_levels(r)) ** 2)))}
                for v in VARIANTS:
                    m = g(v)
                    dm = m - ref
                    dt = corr_t(m) - ref_true
                    row[v] = {"meas": m.tolist(), "d_meas_mean_abs": float(np.abs(dm).mean()),
                              "d_meas_max_abs": float(np.abs(dm).max()), "d_meas_mean": float(dm.mean()),
                              "d_true_mean_abs": float(np.abs(dt).mean()), "d_true_max_abs": float(np.abs(dt).max()),
                              "d_true_mean": float(dt.mean()),
                              "ratio_to_noise_true": float(np.abs(dt).mean() / max(noise_true.mean(), 1e-9)),
                              "material": bool(np.abs(dt).mean() > MATERIAL_TAU
                                               and np.abs(dt).mean() > MATERIAL_NOISE * noise_true.mean())}
                res[f"{c}_Range{r}"] = row
        out["results"][roi] = res
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c in COND:
        for r in (1, 2):
            row = out["results"]["primary_1mm"][f"{c}_Range{r}"]
            print(c, r, "noise_true", round(row["noise_true_mean"], 3),
                  {v: (round(row[v]["d_meas_mean"], 3), round(row[v]["d_true_mean"], 3), row[v]["material"])
                   for v in VARIANTS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
