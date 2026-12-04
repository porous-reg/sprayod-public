"""V4: Nunes et al. (2026) single-scattering correction on our 840 conditions vs the sprayod LUT.

Run from the repo root:  python -m training.nunes.compare
Writes training/results/v4/v4_results.json and nunes_ratios.csv (git-ignored).

Nunes prediction: tau_true = tau_meas / ratio, ratio = 1 - h*omega_sca/g (Eq. 10,
omega_sca = 1). Ratios <= 0 or > 1 are non-physical: they are counted
(``invalid_ratio_count``) and their rows are left out of every metric, for all
models alike, so sprayod and the three Nunes variants are scored on identical rows.

sprayod reference: the V1 evaluation table (hybrid fitted on V1 train only,
variant support_isotonic_tau001) in training/results/lut_v1_eval_table.npz,
evaluated with training.lut.table_predict on the V1 holdout rows.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES, TARGET, load_dataset, split_conditions
from training.lut import TABLE_AXES, table_predict
from training.metrics import metrics
from training.nunes.geometry import (ILLUMINATIONS, f_table, g_h, omega_c_from_fstop,
                                     pyramid_theta_max)
from training.nunes.mie_phase import scattering_pdf

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT_DIR = RESULTS / "v4"
LUT_NPZ = RESULTS / "lut_v1_eval_table.npz"
LUT_KEY = "true_od_support_isotonic_tau001"
V1_JSON = RESULTS / "v1_lut_eval.json"

WAVELENGTH_UM = 0.525
N_PARTICLE = 1.395
N_MEDIUM = 1.000298
HA, FS, DIA = FEATURES[:3]
MEAS = FEATURES[3]
TAU_BINS = {"0_1": (-np.inf, 1.0), "1_2": (1.0, 2.0), "2_4": (2.0, 4.0), "4_8": (4.0, np.inf)}
# extra bins for the report: (0, 1] without the trivial tau_true = 0 rows, and the headline tau <= 2
EXTRA_BINS = {"gt0_1": (0.0, 1.0), "0_2": (-np.inf, 2.0)}
LOW_OD = (0.5, 1.0)
# Multi-Scattering ID 470: measured OD ~ half of the neighbouring F-stops for tau_true 0.5-4
# (source workbook HA0_f5.0_D15.81um_Range1.xlsx). In V1 train, not in the holdout.
ANOMALOUS_CONDITIONS: tuple[tuple[float, float, float], ...] = ((0.0, 5.0, 15.81),)

_PDF: dict[float, tuple[np.ndarray, np.ndarray]] = {}
_TABLE: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {}
_TIMING = {"pdf_s": 0.0, "table_s": 0.0}


def size_parameter(d_um: float) -> float:
    """x = 2*pi*m2*a/lambda, a = d/2 (paper p. 4)."""
    return 2.0 * np.pi * N_MEDIUM * (d_um / 2.0) / WAVELENGTH_UM


def _pdf(d_um: float):
    key = round(float(d_um), 6)
    if key not in _PDF:
        t = time.perf_counter()
        _PDF[key] = scattering_pdf(N_PARTICLE / N_MEDIUM, size_parameter(key))
        _TIMING["pdf_s"] += time.perf_counter() - t
    return _PDF[key]


def _table(d_um: float, f_stop: float, theta_max: float):
    key = (round(float(d_um), 6), float(f_stop), round(theta_max, 9))
    if key not in _TABLE:
        t = time.perf_counter()
        gamma, pdf = _pdf(d_um)
        _TABLE[key] = f_table(gamma, pdf, omega_c_from_fstop(f_stop), theta_max)
        _TIMING["table_s"] += time.perf_counter() - t
    return _TABLE[key]


def nunes_ratios(conditions: pd.DataFrame, illumination: str) -> pd.DataFrame:
    """g, h and tau_meas/tau_true per (half-angle, F-stop, diameter) condition."""
    if illumination not in ILLUMINATIONS:
        raise ValueError(f"illumination must be one of {ILLUMINATIONS}, got {illumination!r}")
    cond = conditions[[HA, FS, DIA]].drop_duplicates().reset_index(drop=True)
    theta_max = pyramid_theta_max(np.radians(max(float(cond[HA].max()), 1e-6))) + 1e-9
    rows = []
    for ha, fs, d in cond.itertuples(index=False):
        gamma, pdf = _pdf(d)
        wc, wd = omega_c_from_fstop(fs), np.radians(ha)
        table = _table(d, fs, theta_max) if illumination != "cone" and wd > 0 else None
        g, h = g_h(illumination, gamma, pdf, wc, wd, table=table)
        rows.append((ha, fs, d, np.degrees(wc), g, h, 1.0 - h / g))
    return pd.DataFrame(rows, columns=[HA, FS, DIA, "omega_c_deg", "g", "h", "ratio"])


# ---------------------------------------------------------------- metrics helpers
def _block(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"rows": int(len(y))}
    if len(y) >= 2:
        out.update(metrics(y, p))
    return out


def _breakdown(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    y = frame[TARGET].to_numpy(float)
    res = {"overall": _block(y, pred), "by_true_od": {}, "by_true_od_extra": {},
           "by_half_angle": {}}
    for key, bins in (("by_true_od", TAU_BINS), ("by_true_od_extra", EXTRA_BINS)):
        for name, (lo, hi) in bins.items():
            m = (y > lo) & (y <= hi)
            if m.any():
                res[key][name] = _block(y[m], pred[m])
    # row composition of each regime by tau_true level
    res["true_od_levels"] = {f"{t:g}": int(n) for t, n in zip(*np.unique(y, return_counts=True))}
    ha = frame[HA].to_numpy(float)
    res["by_half_angle_true_od_le2"] = {}
    for a in sorted(np.unique(ha)):
        m = ha == a
        res["by_half_angle"][f"{a:g}"] = _block(y[m], pred[m])
        m2 = m & (y <= 2.0)
        if m2.any():
            res["by_half_angle_true_od_le2"][f"{a:g}"] = _block(y[m2], pred[m2])
    return res


def _attach(frame: pd.DataFrame, ratios: pd.DataFrame, name: str) -> pd.DataFrame:
    return frame.merge(ratios[[HA, FS, DIA, "ratio"]].rename(columns={"ratio": name}),
                       on=[HA, FS, DIA], how="left", validate="many_to_one")


def _valid(r: np.ndarray) -> np.ndarray:
    return (r > 0.0) & (r <= 1.0)


def _low_od(frame: pd.DataFrame, col: str) -> dict:
    """Nunes ratio vs simulated tau_meas/tau_true at tau_true 0.5 and 1.0."""
    sub = frame[np.isin(frame[TARGET].round(6), LOW_OD)].copy()
    sub["sim_ratio"] = sub[MEAS] / sub[TARGET]
    sub["diff"] = sub[col] - sub["sim_ratio"]
    sub = sub[np.isfinite(sub["diff"])]

    def summ(s: pd.DataFrame) -> dict:
        d = s["diff"].to_numpy()
        return {"rows": int(len(d)), "median_abs_diff": float(np.median(np.abs(d))),
                "median_diff": float(np.median(d)),
                "p25_diff": float(np.percentile(d, 25)), "p75_diff": float(np.percentile(d, 75)),
                "max_abs_diff": float(np.max(np.abs(d)))}

    return {
        "overall": summ(sub),
        "by_true_od": {f"{t:g}": summ(sub[np.isclose(sub[TARGET], t)]) for t in LOW_OD},
        "by_half_angle": {f"{a:g}": summ(g) for a, g in sub.groupby(HA)},
        "by_f_stop": {f"{f:g}": summ(g) for f, g in sub.groupby(FS)},
        "by_half_angle_f_stop": {f"{a:g}|{f:g}": summ(g) for (a, f), g in sub.groupby([HA, FS])},
    }


def _sprayod_lut(frame: pd.DataFrame) -> np.ndarray:
    if not LUT_NPZ.exists():
        raise FileNotFoundError(f"{LUT_NPZ} missing: rebuild with  python -m training.lut_eval")
    z = np.load(LUT_NPZ)
    if LUT_KEY not in z.files:
        raise KeyError(f"{LUT_KEY} not in {LUT_NPZ} (keys: {z.files})")
    table = z[LUT_KEY]
    expect = tuple(len(v) for v in TABLE_AXES.values())
    if table.shape != expect:
        raise ValueError(f"LUT shape {table.shape} != TABLE_AXES {expect}")
    return table_predict(table, TABLE_AXES, frame[FEATURES].to_numpy(float))


# ---------------------------------------------------------------- main evaluation
def drop_conditions(frame: pd.DataFrame, conditions=ANOMALOUS_CONDITIONS) -> pd.DataFrame:
    """Rows whose (half-angle, F-stop, diameter) is not in ``conditions``."""
    key = frame[[HA, FS, DIA]].to_numpy(float)
    bad = np.zeros(len(frame), bool)
    for c in conditions:
        bad |= np.all(np.isclose(key, np.asarray(c, float)), axis=1)
    return frame[~bad].reset_index(drop=True)


def evaluate(dry_run: bool = False, max_conditions: int | None = None,
             exclude: tuple[tuple[float, float, float], ...] = ANOMALOUS_CONDITIONS) -> dict:
    """Nunes (3 illumination variants) on the V1 holdout and all 840 conditions; sprayod on the holdout.

    ``exclude``: conditions additionally left out in the ``*_excl`` blocks of the
    all-condition and low-OD statistics (holdout blocks are never filtered).
    """
    t0 = time.perf_counter()
    df = load_dataset()
    _train, test = split_conditions(df)

    # sprayod LUT sanity check: full holdout vs the V1 evaluation JSON
    p_full = _sprayod_lut(test)
    check = {"rmse_recomputed": float(np.sqrt(np.mean((p_full - test[TARGET]) ** 2))),
             "table_key": LUT_KEY}
    if V1_JSON.exists():
        ref = json.loads(V1_JSON.read_text(encoding="utf-8"))
        check["rmse_v1_json"] = ref["lut_holdout"]["rmse"]
        check["primary_variant_v1_json"] = ref.get("primary_variant")
        check["match"] = bool(abs(check["rmse_recomputed"] - check["rmse_v1_json"]) < 1e-6)

    if max_conditions is not None:
        hc = test[[HA, FS, DIA]].drop_duplicates().sort_values([HA, FS, DIA]).reset_index(drop=True)
        pick = hc.iloc[np.linspace(0, len(hc) - 1, max_conditions).round().astype(int)]
        keys = set(map(tuple, pick.to_numpy()))
        sel = lambda f: f[[tuple(r) in keys for r in f[[HA, FS, DIA]].to_numpy()]].reset_index(drop=True)
        test, df = sel(test), sel(df)

    all_cond = df[[HA, FS, DIA]].drop_duplicates().reset_index(drop=True)
    ratios, runtime = {}, {}
    for ill in ILLUMINATIONS:
        t = time.perf_counter()
        ratios[ill] = nunes_ratios(all_cond, ill)
        runtime[f"ratios_{ill}_s"] = time.perf_counter() - t
    runtime.update({k: v for k, v in _TIMING.items()})
    runtime["unique_diameters"] = len(_PDF)

    invalid = {ill: int((~_valid(r["ratio"].to_numpy())).sum()) for ill, r in ratios.items()}

    def score(frame: pd.DataFrame, with_sprayod: bool) -> dict:
        for ill in ILLUMINATIONS:
            frame = _attach(frame, ratios[ill], ill)
        ok = np.all([_valid(frame[ill].to_numpy()) for ill in ILLUMINATIONS], axis=0)
        used = frame[ok].reset_index(drop=True)
        tau = used[MEAS].to_numpy(float)
        out = {"rows": int(len(used)), "conditions": int(len(used[[HA, FS, DIA]].drop_duplicates())),
               "excluded_invalid_rows": int((~ok).sum()),
               "nunes": {ill: _breakdown(used, tau / used[ill].to_numpy()) for ill in ILLUMINATIONS}}
        if with_sprayod:
            p_s = _sprayod_lut(used)
            out["sprayod_lut"] = _breakdown(used, p_s)
            y = used[TARGET].to_numpy(float)
            rm = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
            out["clipping"] = {
                "sprayod_min_max": [float(p_s.min()), float(p_s.max())],
                **{f"nunes_{ill}_rmse_change_if_clipped_0_8":
                   rm(np.clip(tau / used[ill].to_numpy(), 0, 8)) - rm(tau / used[ill].to_numpy())
                   for ill in ILLUMINATIONS}}
        return out

    df_r = df
    for ill in ILLUMINATIONS:
        df_r = _attach(df_r, ratios[ill], ill)

    result = {
        "holdout": score(test, with_sprayod=True),
        "all_conditions": score(df, with_sprayod=False),
        "all_conditions_excl": score(drop_conditions(df, exclude), with_sprayod=False),
        "low_od_consistency": {ill: _low_od(df_r, ill) for ill in ILLUMINATIONS},
        "low_od_consistency_excl": {ill: _low_od(drop_conditions(df_r, exclude), ill)
                                    for ill in ILLUMINATIONS},
        "excluded_conditions": [list(c) for c in exclude],
        "excluded_in_holdout": int(len(test) - len(drop_conditions(test, exclude))),
        "invalid_ratio_count": invalid,
        "sprayod_lut_check": check,
        "ratio_summary": {ill: {"min": float(r["ratio"].min()), "max": float(r["ratio"].max()),
                                "median": float(r["ratio"].median())} for ill, r in ratios.items()},
        "settings": {"wavelength_um": WAVELENGTH_UM, "n_particle": N_PARTICLE, "n_medium": N_MEDIUM,
                     "omega_c": "atan(135/F / (2*1230))", "omega_sca": 1.0,
                     "illuminations": list(ILLUMINATIONS), "true_od_bins": list(TAU_BINS),
                     "low_od_true_od": list(LOW_OD), "dry_run": dry_run,
                     "max_conditions": max_conditions},
        "runtime_s": runtime,
    }
    runtime["total_s"] = time.perf_counter() - t0
    if not dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "v4_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        merged = ratios["cone"].rename(columns={"g": "g_cone", "h": "h_cone", "ratio": "ratio_cone"})
        for ill in ILLUMINATIONS[1:]:
            merged[f"g_{ill}"] = ratios[ill]["g"]
            merged[f"h_{ill}"] = ratios[ill]["h"]
            merged[f"ratio_{ill}"] = ratios[ill]["ratio"]
        merged.to_csv(OUT_DIR / "nunes_ratios.csv", index=False)
    return result


def _report(r: dict) -> str:
    ho = r["holdout"]
    models = {"sprayod_lut": ho["sprayod_lut"], **{f"nunes_{k}": v for k, v in ho["nunes"].items()}}
    lines = [f"V1 holdout: {ho['rows']} rows, {ho['conditions']} conditions, "
             f"excluded {ho['excluded_invalid_rows']}",
             f"{'model':<20}{'all':>14}" + "".join(f"{b:>14}" for b in TAU_BINS) + "   (RMSE/MAE)"]
    for name, m in models.items():
        cells = [m["overall"]] + [m["by_true_od"].get(b, {}) for b in TAU_BINS]
        lines.append(f"{name:<20}" + "".join(
            f"{c.get('rmse', np.nan):>7.3f}/{c.get('mae', np.nan):<6.3f}" for c in cells))
    lines.append("low-OD consistency (median |Nunes ratio - sim ratio|, tau_true 0.5 & 1.0):")
    for ill, c in r["low_od_consistency"].items():
        per_ha = " ".join(f"{a}:{v['median_abs_diff']:.3f}" for a, v in c["by_half_angle"].items())
        lines.append(f"  {ill:<12} all {c['overall']['median_abs_diff']:.3f} | {per_ha}")
    lines.append("low-OD consistency excluding " + str(r["excluded_conditions"]) + ":")
    for ill, c in r["low_od_consistency_excl"].items():
        lines.append(f"  {ill:<12} all {c['overall']['median_abs_diff']:.3f}")
    lines.append(f"clipping: {r['holdout']['clipping']}")
    lines.append(f"invalid_ratio_count: {r['invalid_ratio_count']}")
    lines.append(f"sprayod LUT check: {r['sprayod_lut_check']}")
    lines.append(f"runtime: {json.dumps({k: round(v, 2) for k, v in r['runtime_s'].items()})}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-conditions", type=int, default=None)
    a = ap.parse_args(argv)
    print(_report(evaluate(dry_run=a.dry_run, max_conditions=a.max_conditions)))


if __name__ == "__main__":
    main()
