"""Export the A1 residual table and model card (staging folder, not src).

Run from the repo root:  python -m training.export_a1 [--out-models PATH]
                         python -m training.export_a1 --golden-only --out-models PATH [--out-golden CSV]
Fits ET-C (SPECS["C_add"], all 840 conditions, seed SEED), evaluates its raw tree output
(target space, no decode, no clip, no monotone step) on every table node and writes
lut.npz (key resid_od + the four axes) and model_card.json. Default output is the
git-ignored training/results/a1/models/; Task 4 copies the files into src/sprayod/models.
--golden-only fits nothing and REQUIRES --out-models (no default, so it never reads staging by accident): it reads the model in --out-models with sprayod.engine.Corrector
and writes the golden CSV (20 held-out rows spread over the HA levels) for tests/test_engine_a1.py.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from sprayod.nunes.ratio import THETA_MAX
from training.data import DATA_CSV, FEATURES, SEED, TARGET, load_dataset, split_conditions
from training.experiments.etc_table import node_ratios
from training.experiments.physics_residual import SPECS, design, fit_et_candidate, load_ratios, lookup_ratio
from training.export_lut import BUILD_BATCH, SIMULATION, _num, _sha256, check_inputs, log
from training.lut import TABLE_AXES, build_table, support_table

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "a1" / "models"
DEFAULT_GOLDEN = Path(__file__).resolve().parents[1] / "tests" / "data" / "golden_a1.csv"
N_ESTIMATORS = 350
ORIGIN_RULE = ("if c(0) > 0: line c(m_c)*tau/m_c on [0, m_c), m_c = first tau > 0 with c >= 0.5; "
               "c(tau<0) = 0; isotonic; clip [0, 8]")


def refuse_a2_mlp_dir(out: Path) -> None:
    """Table exporters (A1, S1, S2) must not write into a folder that holds the a2_mlp model.

    Writing lut.npz + a table card there (src/sprayod/models) replaces the shipped a2_mlp card, and the package
    data (models/*.npz) then has no matching model for a wheel/exe built from it. See docs/training.md.
    """
    card = Path(out) / "model_card.json"
    if card.is_file():
        engine = json.loads(card.read_text(encoding="utf-8")).get("engine")
        if engine == "a2_mlp":
            raise SystemExit(f"refusing to write a table model into {out}: it holds the a2_mlp model "
                             "(rebuild a2_mlp with python -m training.a2.mlp; see docs/training.md)")


def pick_golden_rows(test: pd.DataFrame, n_rows: int = 20) -> pd.DataFrame:
    """Deterministic spread over the HA levels: sort by FEATURES, take evenly spaced rows per HA level.

    7 levels (0, 5, ..., 30): 3 rows each for the first 6 levels, 2 for the last (n_rows = 20).
    """
    test = test.sort_values(FEATURES, kind="stable")
    levels = sorted(test["diffuser_half_angle_deg"].unique())
    base, extra = divmod(n_rows, len(levels))
    parts = []
    for i, ha in enumerate(levels):
        grp = test[test["diffuser_half_angle_deg"] == ha]
        k = min(base + (1 if i < extra else 0), len(grp))
        idx = np.unique(np.round(np.linspace(0, len(grp) - 1, k)).astype(int))
        parts.append(grp.iloc[idx])
    return pd.concat(parts)


def write_golden(model_dir: Path, out_csv: Path) -> pd.DataFrame:
    """Corrector(model_dir) predictions on the 20 golden rows (same rows as export_lut)."""
    from sprayod.domain import Condition
    from sprayod.engine import Corrector

    corr = Corrector(model_dir=model_dir)
    _, test = split_conditions(load_dataset())
    test = pick_golden_rows(test)
    golden = test[FEATURES + [TARGET]].copy()
    golden["R"] = [corr._ratio(Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um))
                   for r in golden.itertuples(index=False)]
    golden["pred"] = [
        float(corr.correct(np.array([[[r.measured_od]]]),
                           Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um)).tau_true[0, 0, 0])
        for r in golden.itertuples(index=False)
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(out_csv.stem + ".tmp.csv")
    golden.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    log(f"golden ({corr.engine}, {len(golden)} rows) written to {out_csv}")
    return golden


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-models", type=Path, default=None,
                    help=f"output folder (default {DEFAULT_OUT}); required with --golden-only")
    ap.add_argument("--workers", type=int, default=8, help="only used if node ratios are not cached")
    ap.add_argument("--golden-only", action="store_true",
                    help="only write the golden CSV from the model already in --out-models")
    ap.add_argument("--out-golden", type=Path, default=DEFAULT_GOLDEN)
    args = ap.parse_args(argv)
    if args.golden_only and args.out_models is None:
        ap.error("--golden-only requires an explicit --out-models (e.g. src/sprayod/models)")
    out = Path(args.out_models) if args.out_models is not None else DEFAULT_OUT
    if args.golden_only:
        write_golden(out, Path(args.out_golden))
        return

    refuse_a2_mlp_dir(out)
    t0 = time.perf_counter()
    ev, bench = check_inputs()
    df = load_dataset()
    ratios = pd.concat([node_ratios(args.workers), load_ratios()], ignore_index=True)  # grid csv last
    spec = SPECS["C_add"]
    log(f"Fitting ET-C on all {len(df)} rows (seed {SEED}) ...")
    model = fit_et_candidate(df, ratios, spec, SEED, n_estimators=N_ESTIMATORS)

    def resid(X: np.ndarray) -> np.ndarray:
        Z, _ = design(X, lookup_ratio(X, ratios), spec.extras)
        return model.tree.predict(Z)

    log("Building residual table ...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in log", category=RuntimeWarning)
        table = build_table(resid, TABLE_AXES, batch=BUILD_BATCH).astype(np.float32)
    sup = support_table(df)
    assert len(sup) == 840 and np.all(np.isfinite(table))

    card = {
        "engine": "a1_resid_nunes",
        "r_method": "nunes_pyramid_tan",
        "theta_max_rad": THETA_MAX,
        "et": {"spec": "C_add", "n_estimators": N_ESTIMATORS, "seed": SEED},
        "origin_rule": ORIGIN_RULE,
        "features": FEATURES,
        "feature_ranges": {c: [_num(df[c].min()), _num(df[c].max())] for c in FEATURES},
        "support": [
            {"diffuser_half_angle_deg": _num(r.diffuser_half_angle_deg), "f_stop": _num(r.f_stop),
             "droplet_diameter_um": _num(r.droplet_diameter_um),
             "measured_od_min": float(r.measured_od_min), "measured_od_max": float(r.measured_od_max)}
            for r in sup.itertuples(index=False)
        ],
        "previous_model": {
            "engine": "lut",
            "v1_metrics": {k: ev[k] for k in ("hybrid_holdout", "lut_holdout", "ratio_rmse", "ratio_mae",
                                              "primary_variant", "accept_ratio", "accepted")},
            "v1_benchmark_gate": bench["gate"],
        },
        "data_sha256": _sha256(DATA_CSV),
        "table_axes_shape": list(table.shape),
        "tau_step": 0.01,
        "simulation": SIMULATION,
        "training": {"rows": int(len(df)), "seed": SEED},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "lightgbm": lightgbm.__version__,
                     "scikit-learn": sklearn.__version__},
    }

    out.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_card = out / "lut.tmp.npz", out / "model_card.tmp.json"
    np.savez_compressed(tmp_npz, resid_od=table,
                        **{k: np.asarray(v, dtype=np.float64) for k, v in TABLE_AXES.items()})
    tmp_card.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp_npz, out / "lut.npz")
    os.replace(tmp_card, out / "model_card.json")
    size = (out / "lut.npz").stat().st_size
    log(f"lut.npz {size / 1e6:.2f} MB; card written to {out}; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
