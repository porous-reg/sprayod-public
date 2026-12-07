"""V2d supplementary scoring of the released model (post-protocol, 2026-12-07).

    python -m training.experiments.v2d_supp_released

Why: V2d (training/results/v2d/v2d_eval.json) scored method (a) = a2_mlp 73b91862..., which was later replaced
by the ID 470-corrected model fcf60738... (V2e). An external review asked for the V2d numbers of the released
model. The user allowed this second use of the V2d data on 2026-12-07.

Status: SUPPLEMENTARY and POST-PROTOCOL. The V2d result of record stays v2d_eval.json. V2d data were not used
to train or select the released model (training/a2/merge.py refuses V2d records), but this is a second look at
a hold-out set and must be reported as such.

Method: training.v2d.evaluate.evaluate() unchanged (same runs, criteria, methods b-e, metrics, bootstrap seed
20261120, SOTA rule), with (a) = the shipped model at run time (expected sha256 fcf60738...). In addition, a
paired condition bootstrap of RMSE(released) - RMSE(replaced 73b91862...) is computed with the same seed; the
replaced model is read from git commit 198a6cd (sha256 checked).
Output: training/results/experiments/v2d_supp_released.json (written once).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from sprayod.engine import Corrector
from training.v2b.evaluate import _predict, _rows
from training.v2d import evaluate as v2d

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "v2d_supp_released.json"
RELEASED_SHA = "fcf60738cf58be11c0cb68a5eefedbedef01ba7f856e7dd8011fa4fa67343655"
REPLACED_SHA = "73b91862fff40e5ce2240679a9d4bdb18e0e429dba3c2abbddff6170f0764823"
REPLACED_COMMIT = "198a6cd"
REPLACED_CACHE = ROOT / "training" / "results" / "experiments" / "models_73b918"


def replaced_model() -> Corrector:
    REPLACED_CACHE.mkdir(parents=True, exist_ok=True)
    for name in ("mlp.npz", "model_card.json"):
        data = subprocess.run(["git", "show", f"{REPLACED_COMMIT}:src/sprayod/models/{name}"], cwd=ROOT,
                              capture_output=True, check=True).stdout
        (REPLACED_CACHE / name).write_bytes(data)
    c = Corrector(model_dir=REPLACED_CACHE)
    if c.model_sha256 != REPLACED_SHA:
        raise SystemExit(f"replaced model sha256 {c.model_sha256} != {REPLACED_SHA}")
    return c


def main() -> int:
    if OUT.exists():
        print(f"ABORT: {OUT} exists; this supplementary scoring is done once")
        return 2
    methods = v2d.build_methods()
    if methods["a"].model_sha256 != RELEASED_SHA:
        raise SystemExit(f"shipped model sha256 {methods['a'].model_sha256} != released {RELEASED_SHA}")
    out = v2d.evaluate(methods=methods)
    runs = json.loads(v2d.RUNS.read_text(encoding="utf-8"))
    old = replaced_model()
    pair = {}
    for name, key in (("primary", "measured_od_roi1mm"), ("secondary_60pct", "measured_od")):
        rows = _rows(runs, key)
        pa, _ = _predict(methods["a"], runs, key)
        po, _ = _predict(old, runs, key)
        ea, eo = pa - rows["true"], po - rows["true"]
        ra, ro = float(np.sqrt(np.mean(ea ** 2))), float(np.sqrt(np.mean(eo ** 2)))
        pair[name] = {"rmse_released": ra, "rmse_replaced": ro, "diff": ra - ro,
                      "bootstrap": v2d.bootstrap_diff(ea, eo, rows["cond"])}
    out["supplementary"] = {
        "status": "post-protocol supplementary scoring; NOT the V2d result of record",
        "result_of_record": "training/results/v2d/v2d_eval.json",
        "a_is": f"released model {RELEASED_SHA}", "allowed_by": "user, 2026-12-07",
        "released_vs_replaced": pair,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "record_sha256": hashlib.sha256((ROOT / "training/results/v2d/v2d_eval.json").read_bytes()).hexdigest()}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name in ("primary", "secondary_60pct"):
        r = out[name]
        print(name, {k: round(v["overall"]["rmse"], 4) for k, v in r["methods"].items()},
              r["sota"]["verdict"], [round(x, 4) for x in r["sota"]["bootstrap"]["ci95"]],
              "trusted", r["a_trusted_tau_meas_max"])
        p = pair[name]
        print("  released - replaced", round(p["diff"], 4), [round(x, 4) for x in p["bootstrap"]["ci95"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
