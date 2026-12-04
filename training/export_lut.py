"""Export the v1 LUT and model card (rollback / reference only).

Run from the repo root:  python -m training.export_lut [--out-models DIR] [--out-golden CSV]
Refits the hybrid on all rows (seed SEED), builds the table, applies the
support_isotonic monotone step (support from all 840 conditions), and writes
lut.npz, model_card.json and golden_v1.csv.

Since A1 (2026-11-06) src/sprayod/models ships the A1 model (python -m training.export_a1).
So the default output is the staging folder training/results/v1_export/ (git-ignored).
Writing into src/sprayod/models or tests/data/golden_v1.csv needs an explicit
--out-models / --out-golden. The v1 files are kept in tests/data/v1_model.
"""
from __future__ import annotations

import hashlib
import json
import os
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
RESULTS = Path(__file__).resolve().parent / "results"
MODELS = RESULTS / "v1_export"  # default output: staging, NOT src/sprayod/models (that ships A1)
GOLDEN = MODELS / "golden_v1.csv"  # default: staging, NOT tests/data/golden_v1.csv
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


def check_inputs() -> tuple[dict, dict]:
    """Fail early with a clear message if gitignored inputs are missing; return (lut_eval, benchmark)."""
    needs = [
        (DATA_CSV, "the V1 dataset CSV (see training.data.DATA_CSV)"),
        (RESULTS / "v1_lut_eval.json", "run `python -m training.lut_eval` first"),
        (RESULTS / "v1_benchmark.json", "run `python -m training.benchmark` first"),
    ]
    missing = [f"{path}: {hint}" for path, hint in needs if not Path(path).is_file()]
    if missing:
        sep = chr(10) + "  "
        raise FileNotFoundError("export_lut inputs missing:" + sep + sep.join(missing))
    ev = json.loads((RESULTS / "v1_lut_eval.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS / "v1_benchmark.json").read_text(encoding="utf-8"))
    return ev, bench


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-models", type=Path, default=None, help=f"default {MODELS}")
    ap.add_argument("--out-golden", type=Path, default=None, help=f"default {GOLDEN}")
    args = ap.parse_args(argv)
    models_dir = Path(args.out_models) if args.out_models else MODELS
    golden_path = Path(args.out_golden) if args.out_golden else GOLDEN
    t0 = time.perf_counter()
    ev, bench = check_inputs()
    df = load_dataset()
    log(f"Fitting hybrid on all {len(df)} rows (seed {SEED}) ...")
    model = fit_hybrid(df, SEED, log=log)
    log("Building raw table ...")
    raw = build_table(model.predict, TABLE_AXES, batch=BUILD_BATCH)
    sup = support_table(df)
    assert len(sup) == 840
    table = make_monotone(raw, TABLE_AXES, sup, method=DEFAULT_MONOTONE).astype(np.float32)
    assert np.all(np.diff(table, axis=-1) >= 0)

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
    _, test = split_conditions(df)
    test = test.sort_values(FEATURES[:3], kind="stable").head(20)
    golden = test[FEATURES + [TARGET]].copy()
    golden["pred"] = table_predict(table, TABLE_AXES, golden[FEATURES].to_numpy(dtype=float))

    # Everything computed; write temp files, then replace atomically.
    models_dir.mkdir(parents=True, exist_ok=True)
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_card, tmp_gold = models_dir / "lut.tmp.npz", models_dir / "model_card.tmp.json", golden_path.with_name("golden.tmp.csv")
    np.savez_compressed(tmp_npz, true_od=table,
                        **{k: np.asarray(v, dtype=np.float64) for k, v in TABLE_AXES.items()})
    tmp_card.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    golden.to_csv(tmp_gold, index=False)
    os.replace(tmp_npz, models_dir / "lut.npz")
    os.replace(tmp_card, models_dir / "model_card.json")
    os.replace(tmp_gold, golden_path)
    size = (models_dir / "lut.npz").stat().st_size
    log(f"lut.npz {size / 1e6:.2f} MB; card + golden written; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
