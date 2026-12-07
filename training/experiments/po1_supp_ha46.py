"""PO1 supplementary run (post-protocol, 2026-12-07): diffuser half-angle 4.6 deg and the released model.

    python -m training.experiments.po1_supp_ha46

Why: the one pre-registered PO1 run (training/results/po1_mass/po1_result.json, verdict "fail") used
HA 2.3 deg; the erratum of 2026-12-04 says the diffuser HALF-angle is 4.6 deg. That run also used the model
that was later replaced (a2_mlp 73b91862...). An external review asked for the PO1 numbers with the correct
half-angle and the released model (fcf60738...). The user allowed this re-run on 2026-12-07.

Status: SUPPLEMENTARY and POST-PROTOCOL. It does not replace the pre-registered result, which stays the
result of record. The PO1 data were already seen; this run cannot confirm the pre-registered hypothesis.

What changes against the pre-registered run (nothing else):
  1. HA_DEG 2.3 -> 4.6 (cine_pass.variants and the Nunes ratio in run.py);
  2. the sensitivity scenario "ha-2.5" is 2.1 deg, inside the model domain, so it is no longer listed
     as out of domain;
  3. the model is the shipped one at run time (Corrector(), sha256 recorded by run_full);
  4. output folder training/results/po1_mass_supp_ha46/ (the pre-registered folder is not touched).
The pipeline, cines, ROI, frame rules, metrics and the decision rule are the pre-registered ones (code under
training/po1_mass at the commit recorded in the result). The decision block is reported with the label
"supplementary"; it is not a new verdict on the pre-registered hypothesis.
"""
from __future__ import annotations

import json
from pathlib import Path

from training.po1_mass import cine_pass, run

HA_SUPP = 4.6
OUT = Path(__file__).resolve().parents[1] / "results" / "po1_mass_supp_ha46"
RECORD_OF_RESULT = "training/results/po1_mass/po1_result.json"


def main() -> int:
    if (OUT / "po1_result.json").exists():
        print(f"ABORT: {OUT / 'po1_result.json'} exists; this supplementary run is done once")
        return 2
    cine_pass.HA_DEG = HA_SUPP
    run.HA_DEG = HA_SUPP
    run.OUT_OF_DOMAIN = ()
    try:
        out = run.run_full(results_dir=OUT)
    except (run.LowMemory, run.StaleCache, FileExistsError, ValueError) as e:
        print(f"ABORT: {e}")
        return 2
    res = json.loads(out.read_text(encoding="utf-8"))
    res["supplementary"] = {
        "status": "post-protocol supplementary run; NOT the pre-registered result",
        "result_of_record": RECORD_OF_RESULT,
        "changes": {"ha_deg": [2.3, HA_SUPP], "out_of_domain_scenarios": [["ha-2.5"], []],
                    "model": "shipped model at run time (see hashes.model_sha256)"},
        "allowed_by": "user, 2026-12-07",
    }
    run.write_json_atomic(out, res)
    print(f"supplementary verdict label: {res['decision'].get('verdict')}  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
