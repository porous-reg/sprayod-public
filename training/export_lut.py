"""Export the production LUT and model card into src/sprayod/models.

Run from the repo root:  python -m training.export_lut
Refits the hybrid on all rows (seed SEED), builds the table, applies the
support_isotonic monotone step (support from all 840 conditions), and writes
lut.npz, model_card.json and tests/data/golden_v1.csv.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from training.data import DATA_CSV, FEATURES, SEED, TARGET, load_dataset, split_conditions
from training.hybrid import fit_hybrid
from training.lut import DEFAULT_MONOTONE, TABLE_AXES, build_table, make_monotone, support_table, table_predict

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "src" / "sprayod" / "models"
GOLDEN = ROOT / "tests" / "data" / "golden_v1.csv"
RESULTS = Path(__file__).resolve().parent / "results"
ACCEPT_RATIO = 1.025
BUILD_BATCH = 250_000
PAPER_NOTE = "LUT variant and 1.025 threshold chosen after V1 holdout; see docs/paper_notes.md"
SIMULATION = {"f_sim_mm": 135, "z_sim_mm": 1230, "wavelength_nm": 525, "n_particle": 1.395, "n_medium": 1.000298}


def log(msg: str) -> None:
    print(msg, flush=True)


def _num(v: float):
    v = float(v)
    return int(v) if v.is_integer() else v


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    df = load_dataset()
    log(f"Fitting hybrid on all {len(df)} rows (seed {SEED}) ...")
    model = fit_hybrid(df, SEED, log=log)
    log("Building raw table ...")
    raw = build_table(model.predict, TABLE_AXES, batch=BUILD_BATCH)
    sup = support_table(df)
    assert len(sup) == 840
    table = make_monotone(raw, TABLE_AXES, sup, method=DEFAULT_MONOTONE).astype(np.float32)
    assert np.all(np.diff(table, axis=-1) >= 0)

    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODELS / "lut.npz", true_od=table,
                        **{k: np.asarray(v, dtype=np.float64) for k, v in TABLE_AXES.items()})

    ev = json.loads((RESULTS / "v1_lut_eval.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS / "v1_benchmark.json").read_text(encoding="utf-8"))
    card = {
        "engine": "lut",
        "features": FEATURES,
        "feature_ranges": {c: [_num(df[c].min()), _num(df[c].max())] for c in FEATURES},
        "support": [
            {"diffuser_half_angle_deg": _num(r.diffuser_half_angle_deg), "f_stop": _num(r.f_stop),
             "droplet_diameter_um": _num(r.droplet_diameter_um),
             "measured_od_min": float(r.measured_od_min), "measured_od_max": float(r.measured_od_max)}
            for r in sup.itertuples(index=False)
        ],
        "v1_metrics": {
            "hybrid_holdout": ev["hybrid_holdout"],
            "lut_holdout": ev["lut_holdout"],
            "ratio_rmse": ev["ratio_rmse"],
            "ratio_mae": ev["ratio_mae"],
            "primary_variant": ev["primary_variant"],
            "accept_ratio": ev["accept_ratio"],
            "accepted": ev["accepted"],
        },
        "v1_benchmark_gate": bench["gate"],
        "data_sha256": _sha256(DATA_CSV),
        "table_axes_shape": list(table.shape),
        "monotone_method": DEFAULT_MONOTONE,
        "tau_step": 0.01,
        "lut_accept_ratio": ACCEPT_RATIO,
        "paper_note": PAPER_NOTE,
        "simulation": SIMULATION,
        "training": {"rows": int(len(df)), "seed": SEED},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "lightgbm": lightgbm.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    (MODELS / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")

    _, test = split_conditions(df)
    test = test.sort_values(FEATURES[:3], kind="stable").head(20)
    golden = test[FEATURES + [TARGET]].copy()
    golden["pred"] = table_predict(table, TABLE_AXES, golden[FEATURES].to_numpy(dtype=float))
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    golden.to_csv(GOLDEN, index=False)
    size = (MODELS / "lut.npz").stat().st_size
    log(f"lut.npz {size / 1e6:.2f} MB; card + golden written; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
