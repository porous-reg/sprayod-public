"""Cache the data for Figs. 2-6 (Sections 2-3).

- V2d predictions (measured_od_roi1mm, the primary key) of: (a) the model evaluated in Section 3
  (src/sprayod/models at commit d954f90, restored with git show), (e) physics term only, no correction.
- Correction curves of the released model and of 1/R for three V2d conditions (Figs. 3-4).
- Unique training conditions (training CSV + AL + V2 + V2b; V2c/V2d/G are never read by
  training.a2.merge), V2d and V2e test conditions (Fig. 2).
Output: ../data/fig_sec23.npz. RMSE of (a) and (e) is printed and must equal v2d_eval.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from sprayod.engine import Corrector  # noqa: E402
from sprayod.domain import Condition  # noqa: E402
from training.a2 import merge  # noqa: E402
from training.v2d.evaluate import S1_CACHE, PhysicsOnly, materialise_s1  # noqa: E402
from training.v2b.evaluate import _predict, _rows  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "fig_sec23.npz"
CACHE_A = HERE.parent / "data" / "model_d954f90"
KEY = "measured_od_roi1mm"
FIG3_CONDS = ("D23", "D13", "D09")


def restore_model_a() -> Path:
    CACHE_A.mkdir(parents=True, exist_ok=True)
    for name in ("mlp.npz", "model_card.json"):
        blob = subprocess.run(["git", "show", f"d954f90:src/sprayod/models/{name}"], cwd=ROOT,
                              check=True, capture_output=True).stdout
        (CACHE_A / name).write_bytes(blob)
    return CACHE_A


def main() -> None:
    runs = json.loads((ROOT / "training/results/v2d/v2d_runs.json").read_text(encoding="utf-8"))
    rows = _rows(runs, KEY)
    a = Corrector(model_dir=restore_model_a())
    e = PhysicsOnly(model_dir=materialise_s1(S1_CACHE))
    pa, _ = _predict(a, runs, KEY)
    pe, _ = _predict(e, runs, KEY)
    ev = json.loads((ROOT / "training/results/v2d/v2d_eval.json").read_text(encoding="utf-8"))["primary"]["methods"]
    for name, p, k in (("a", pa, "a"), ("e", pe, "e")):
        r = float(np.sqrt(np.mean((p - rows["true"]) ** 2)))
        print(f"RMSE {name}: {r:.4f}  (v2d_eval.json {ev[k]['overall']['rmse']:.4f})")

    rel = Corrector()
    tau = np.linspace(0.0, 5.0, 201)
    curves = {}
    for cid in FIG3_CONDS:
        r0 = next(r for r in runs if r["cond"] == cid)
        cond = Condition(r0["half_angle_deg"], r0["f_stop"], r0["diameter_um"])
        curves[f"curve_{cid}"] = rel.correct(tau, cond).tau_true
        curves[f"invR_{cid}"] = np.full(1, 1.0 / rel._ratio(cond))
        pts = [(t, m) for r in runs if r["cond"] == cid for t, m in zip(r["true_od"], r[KEY])]
        curves[f"mc_{cid}"] = np.array(pts)
        curves[f"cond_{cid}"] = np.array([cond.half_angle_deg, cond.n_eq, cond.diameter_um])

    frame = merge.training_frame(include_selection=True, csv_fixes=True)
    cols = ["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um"]
    train = frame[cols + ["source"]].drop_duplicates(subset=cols)
    v2e = json.loads((ROOT / "training/results/v2e/v2e_runs.json").read_text(encoding="utf-8"))
    cset = lambda rr: np.array(sorted({(r["half_angle_deg"], r["f_stop"], r["diameter_um"]) for r in rr}))
    np.savez(OUT, true=rows["true"], meas=rows["meas"], cond=rows["cond"], pred_a=pa, pred_e=pe, tau=tau,
             train_cond=train[cols].to_numpy(float), train_grid=(train["source"] == "csv").to_numpy(),
             v2d_cond=cset(runs), v2e_cond=cset(v2e), **curves)
    print("wrote", OUT, "train conditions", len(train))


if __name__ == "__main__":
    main()
