"""G3 mass-closure test: A1-corrected liquid mass vs injected mass (ECN Spray G3, iso-octane).

    python -m training.g3_mass.run              # process all PLVF files, write JSON + figures
    python -m training.g3_mass.run --plot-only  # figures + summary from the saved JSON

Writes training/results/g3_mass/ (git-ignored): g3_mass_raw.json (per-frame sums), g3_mass_summary.json,
fig_mass_case_a.png, fig_ratio_case_a.png, fig_peak_ratio_cases.png, fig_ecn_roi.png.
Design: docs/superpowers/specs/2026-11-12-g3-mass-closure-design.md.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from sprayod.camera import angle_from_ref_fstop, ref_fstop
from sprayod.domain import (FLAG_ABOVE_TRUSTED, FLAG_NAN, FLAG_OUT_OF_SUPPORT, FLAG_SATURATED, Condition,
                            DomainError)
from sprayod.engine import Corrector
from training.g3_mass import (C_EXT_PAPER_MM2, D_PAPER_UM, DUR_HYD_US, FPS, PIXEL_MM, RHO_HOT, RHO_PAPER_15C,
                              RHO_PRIMARY, T_RATIO_MIN_MS, c_ext_mie_mm2, cell_times_ms, droplet_volume_mm3,
                              half_angle_deg_from_full_mrad, injected_mass_mg, injected_mass_roi_mg, load_ecn_roi,
                              mass_mg, peak_ratio, roi_cumulative_mg, soi_cell)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "g3_mass"
DATA = Path(r"B:\Research\ML_Data\iso-octane\G3")
MIN_FREE_GB = 12.0
STACK_GB = 1.3  # float64 cells + float32 stack while loading one file
CHUNK = 20
SPRAY_TAU = 0.05  # spray region: measured tau > 0.05 (examples/g2_plvf/README.md)
NEAR_NOZZLE_MM = 10.0
BASE = slice(1, 16)  # background cells (cell 0 is an outlier)
EOI_MS = DUR_HYD_US / 1e3
T_LATE_MS = 0.3  # peak ratio also over t >= 0.3 ms, where the injection-rate shape matters little

# Invalid pixels: out of support, NaN, saturated. Bit 8 (FLAG_ABOVE_TRUSTED, measured tau > card
# trusted_tau_meas_max) means a larger expected error, not invalid: it is counted separately.
FLAG_INVALID = FLAG_OUT_OF_SUPPORT | FLAG_NAN | FLAG_SATURATED

# ECN Spray G ROI (GM tube, AV67-028, 20 MPa, 680 us); source URL in training/g3_mass/data/README.md
ECN_ROI_CSV = Path(__file__).resolve().parent / "data" / "Delphi_ECN_AV67-28_20MPa_680us_ROI.csv"
M_INJ_SHAPES = ("linear", "trapezoid", "ecn_roi", "ecn_roi_10mg")
ROI_SMOOTH_CELLS = 5  # apparent ROI: centred moving average over 5 cells (74.4 us) of np.gradient(m, t)

THETA_A = half_angle_deg_from_full_mrad(69.3)  # 1.985 deg (69.3 mrad as full angle)
THETA_B = np.degrees(69.3e-3)  # 3.97 deg (69.3 mrad as half angle): out of domain
THETA_EDGE = angle_from_ref_fstop(1.0)  # 3.141 deg, domain edge
# User decision 2026-11-12: the "20 deg" diffuser is the FULL angle -> HA 10 deg is the setup.
# ha0 / ha5 / c (HA 20) are kept only for a short sensitivity note ("not the setup").
CONDS_VIEW = {"a": (10.0, THETA_A), "b_edge": (10.0, THETA_EDGE)}
CONDS_FULL = {**CONDS_VIEW, "c": (20.0, THETA_A), "ha0": (0.0, THETA_A), "ha5": (5.0, THETA_A)}
CONDS_A = {"a": (10.0, THETA_A)}
VIEWS = ("p2020_primary", "p2020_ternary")  # 0 and 22.5 deg; 11.25 deg excluded (user decision 2026-11-12)

# (file key) -> (path, family, view, d_um, conditions)
FILES = {
    "p2020_primary": (DATA / "primary" / "PLVF.mat", "2020", "primary", 7.0, CONDS_FULL),
    "p2020_ternary": (DATA / "ternary" / "PLVF.mat", "2020", "ternary", 7.0, CONDS_VIEW),
    # limitation record only: PLV scale factor of the 7um_angle20 file vs the 2020 file (no correction run)
    "a20_primary": (DATA / "7um_angle20" / "primary" / "PLVF.mat", "angle20", "primary", 7.0, {}),
    **{f"p2020_primary_{d}um": (DATA / "primary" / f"{d}um_PLVF.mat", "2020", "primary", float(d), CONDS_A)
       for d in (6, 8, 10, 12)},
}


def free_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024**3


def load_plv(path: Path) -> np.ndarray:
    if free_gb() - STACK_GB < MIN_FREE_GB:
        raise MemoryError(f"free RAM {free_gb():.1f} GB; need >= {MIN_FREE_GB + STACK_GB:.1f} GB to load {path}")
    m = sio.loadmat(str(path))
    cells = m["PLVF"].ravel()
    stack = np.stack([np.asarray(c, dtype=np.float32) for c in cells])
    del m, cells
    gc.collect()
    return stack


def invalid_mask(flags: np.ndarray) -> np.ndarray:
    """True where the corrected value is invalid (bits 1, 2, 4). Bit 8 alone is NOT invalid."""
    return (np.asarray(flags) & FLAG_INVALID) != 0


def above_trusted_mask(flags: np.ndarray) -> np.ndarray:
    return (np.asarray(flags) & FLAG_ABOVE_TRUSTED) != 0


def m_inj_mg(t_ms, shape: str = "linear", t_soi_ms: float = 0.0) -> np.ndarray:
    """Injected cumulative mass [mg]. linear / trapezoid: 10 mg ramps (780 us). ecn_roi: cumulative ECN ROI
    (negative values clipped), total as measured (10.16 mg). ecn_roi_10mg: same shape scaled to 10 mg.
    All start at t_soi_ms (ECN ROI time 0 = its hydraulic SOI, it rises at 0.007 ms)."""
    if shape in ("linear", "trapezoid"):
        return injected_mass_mg(t_ms, shape, t_soi_ms=t_soi_ms)
    if shape not in ("ecn_roi", "ecn_roi_10mg"):
        raise ValueError(f"unknown m_inj shape {shape!r}")
    tr, r = load_ecn_roi(ECN_ROI_CSV)
    return injected_mass_roi_mg(t_ms, tr, r, m_tot=10.0 if shape == "ecn_roi_10mg" else None, t_soi_ms=t_soi_ms)


def nozzle_col(stack: np.ndarray, thr: float = 2e-4) -> int:
    """Smallest column with liquid in the first spray cells (spray goes towards +column)."""
    tot = stack.sum(axis=(1, 2), dtype=np.float64)
    k = soi_cell(tot, BASE)
    cols = np.nonzero((stack[k : k + 4] > thr).any(axis=(0, 1)))[0]
    return int(cols.min())


def process(stack: np.ndarray, c_ext: float, d_um: float, conds: dict, corr: Corrector) -> dict:
    """Per-cell sums of measured and corrected tau, and flag counts, for each condition."""
    n = stack.shape[0]
    k_tau = c_ext / droplet_volume_mm3(d_um)
    col0 = nozzle_col(stack)
    near = np.zeros(stack.shape[2], dtype=bool)
    near[col0 : col0 + int(round(NEAR_NOZZLE_MM / PIXEL_MM)) + 1] = True
    out = {"c_ext_mm2": c_ext, "d_um": d_um, "k_tau": k_tau, "nozzle_col": col0,
           "sum_plv": np.zeros(n), "sum_tau_meas": np.zeros(n), "n_spray": np.zeros(n), "n_spray_near": np.zeros(n),
           "max_tau_meas": np.zeros(n), "conds": {}}
    cond_objs = {}
    for name, (ha, th) in conds.items():
        cond = Condition(ha, ref_fstop(th), d_um)
        lo, hi = corr.domain.support(cond)
        cond_objs[name] = cond
        out["conds"][name] = {"half_angle_deg": ha, "theta_c_deg": th, "n_eq": cond.n_eq, "support": [lo, hi],
                              "nunes_R": corr._ratio(cond), **{k: np.zeros(n) for k in (
                                  "sum_tau_true", "sum_tau_true_supp", "n_flag_spray", "n_flag_near",
                                  "n_out_of_support", "n_nan", "sum_tau_meas_flagged", "n_above_trusted_spray",
                                  "n_above_trusted_near", "sum_tau_meas_above_trusted", "sum_tau_true_above_trusted")}}
        out["conds"][name]["trusted_tau_meas_max"] = corr.trusted_tau_meas_max
    for s in range(0, n, CHUNK):
        tau = stack[s : s + CHUNK].astype(np.float32) * np.float32(k_tau)
        sl = slice(s, s + tau.shape[0])
        spray = tau > SPRAY_TAU
        spray_near = spray & near[None, None, :]
        out["sum_plv"][sl] = stack[sl].sum(axis=(1, 2), dtype=np.float64)
        out["sum_tau_meas"][sl] = tau.sum(axis=(1, 2), dtype=np.float64)
        out["n_spray"][sl] = spray.sum(axis=(1, 2))
        out["n_spray_near"][sl] = spray_near.sum(axis=(1, 2))
        out["max_tau_meas"][sl] = tau.max(axis=(1, 2))
        for name, cond in cond_objs.items():
            r = corr.correct(tau, cond, chunk_frames=CHUNK)
            o = out["conds"][name]
            flagged = invalid_mask(r.flags)  # bits 1|2|4 only; bit 8 (above trusted) is not invalid
            above = above_trusted_mask(r.flags)
            o["sum_tau_true"][sl] = r.tau_true.sum(axis=(1, 2), dtype=np.float64)
            o["sum_tau_true_supp"][sl] = np.where(flagged, tau, r.tau_true).sum(axis=(1, 2), dtype=np.float64)
            o["n_flag_spray"][sl] = (flagged & spray).sum(axis=(1, 2))
            o["n_flag_near"][sl] = (flagged & spray_near).sum(axis=(1, 2))
            o["n_out_of_support"][sl] = ((r.flags & FLAG_OUT_OF_SUPPORT) != 0).sum(axis=(1, 2))
            o["n_nan"][sl] = ((r.flags & FLAG_NAN) != 0).sum(axis=(1, 2))
            o["sum_tau_meas_flagged"][sl] = np.where(flagged & spray, tau, 0).sum(axis=(1, 2), dtype=np.float64)
            o["n_above_trusted_spray"][sl] = (above & spray).sum(axis=(1, 2))
            o["n_above_trusted_near"][sl] = (above & spray_near).sum(axis=(1, 2))
            o["sum_tau_meas_above_trusted"][sl] = np.where(above & spray, tau, 0).sum(axis=(1, 2), dtype=np.float64)
            o["sum_tau_true_above_trusted"][sl] = np.where(above, r.tau_true, 0).sum(axis=(1, 2), dtype=np.float64)
            del r, flagged, above
        del tau, spray, spray_near
    return out


def _tolist(o):
    if isinstance(o, dict):
        return {k: _tolist(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_all() -> dict:
    corr = Corrector()
    raw = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "fps": FPS, "pixel_mm": PIXEL_MM,
                    "model_sha256": corr.model_sha256, "card_sha256": corr.card_sha256},
           "domain_b": None, "files": {}}
    try:
        corr.correct(np.zeros(1, np.float32), Condition(10.0, ref_fstop(THETA_B), D_PAPER_UM))
        raw["domain_b"] = {"theta_c_deg": THETA_B, "in_domain": True}
    except DomainError as e:
        raw["domain_b"] = {"theta_c_deg": THETA_B, "n_eq": ref_fstop(THETA_B), "in_domain": False, "error": str(e),
                           "theta_c_max_deg": THETA_EDGE}
    ref_sum = {}  # 2020 7 um totals per view, for the PLV ratio of other files
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for key, (path, family, view, d, conds) in FILES.items():
        t0 = time.time()
        cf = cache / f"{key}.json"
        if cf.exists():  # resume after an interrupted run (e.g. the free-RAM guard)
            entry = json.loads(cf.read_text(encoding="utf-8"))
            if (entry.get("model_sha256") == corr.model_sha256 and entry.get("card_sha256") == corr.card_sha256
                    and set(entry["conds"]) == set(conds)):
                raw["files"][key] = entry
                if family == "2020" and d == D_PAPER_UM:
                    v = next(iter(entry["variants"].values()))
                    ref_sum[view] = np.asarray(v["sum_plv"])
                print(f"[{key}] cached", flush=True)
                continue
        print(f"[{key}] loading {path} (free {free_gb():.1f} GB)", flush=True)
        stack = load_plv(path)
        if not np.isfinite(stack).all():
            print(f"  warning: {np.count_nonzero(~np.isfinite(stack))} non-finite values", flush=True)
        entry = {"path": str(path), "family": family, "view": view, "d_um": d, "shape": list(stack.shape),
                 "min": float(stack.min()), "max": float(stack.max()), "variants": {}}
        tot = stack.sum(axis=(1, 2), dtype=np.float64)
        entry["soi_cell_rule"] = soi_cell(tot, BASE)
        if family == "2020" and d == D_PAPER_UM:
            ref_sum[view] = tot
        ref = ref_sum.get(view)
        if ref is not None and not (family == "2020" and d == D_PAPER_UM):
            sel = slice(30, 120)
            ratio = tot[sel] / ref[sel]
            entry["plv_ratio_to_2020_7um"] = {"median": float(np.median(ratio)), "min": float(ratio.min()),
                                              "max": float(ratio.max())}
        if d == D_PAPER_UM:
            variants = {"paper": C_EXT_PAPER_MM2}  # for angle20 this is the "literal" variant
        else:
            r = entry["plv_ratio_to_2020_7um"]["median"]
            # same tau as the 7 um file: PLV_d / PLV_7 = (v_d / C_d) / (v_7 / C_7)
            c_file = C_EXT_PAPER_MM2 * droplet_volume_mm3(d) / droplet_volume_mm3(D_PAPER_UM) / r
            variants = {"mie": c_ext_mie_mm2(d), "file": c_file}
        for vname, c in variants.items():
            print(f"  variant {vname}: C_ext = {c:.4e} mm2", flush=True)
            entry["variants"][vname] = process(stack, c, d, conds, corr)
        del stack
        gc.collect()
        entry["model_sha256"], entry["card_sha256"], entry["conds"] = corr.model_sha256, corr.card_sha256, sorted(conds)
        raw["files"][key] = _tolist(entry)
        cf.write_text(json.dumps(raw["files"][key]), encoding="utf-8")
        print(f"  done in {time.time() - t0:.0f} s (free {free_gb():.1f} GB)", flush=True)
    raw["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return raw


# ------------------------------------------------------------------ analysis
def _sub_base(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x - x[BASE].mean()


def case_series(raw: dict, file_key, variant: str, cond: str | None, kind: str = "a1",
                rho: float = RHO_PRIMARY, base: bool = True) -> np.ndarray:
    """Liquid mass [mg] per cell. kind: 'uncorr', 'a1', 'a1_supp' (flagged pixels uncorrected), 'a1_fullq'.

    file_key may be a tuple of files (views): the result is their mean.
    """
    if isinstance(file_key, (tuple, list)):
        return np.mean([case_series(raw, k, variant, cond, kind, rho, base) for k in file_key], axis=0)
    v = raw["files"][file_key]["variants"][variant]
    d, c = v["d_um"], v["c_ext_mm2"]
    vol = droplet_volume_mm3(d)
    if kind == "uncorr":
        s = np.asarray(v["sum_tau_meas"]) * vol / c
    else:
        o = v["conds"][cond]
        key = "sum_tau_true_supp" if kind == "a1_supp" else "sum_tau_true"
        c_back = c_ext_mie_mm2(d) if kind == "a1_fullq" else c
        s = np.asarray(o[key]) * vol / c_back
    s = _sub_base(s) if base else s
    return mass_mg(s, rho)


def _exceed(t, m, minj) -> list[float] | None:
    """[first, last] time (t >= T_RATIO_MIN_MS) where m > minj, or None."""
    sel = (t >= T_RATIO_MIN_MS) & (m > minj)
    return [float(t[sel].min()), float(t[sel].max())] if sel.any() else None


def _at(t, x, t_q):
    return float(np.interp(t_q, t, x))


def case_summary(raw: dict, file_key: str, variant: str, cond: str | None, kind: str) -> dict:
    keys = list(file_key) if isinstance(file_key, (tuple, list)) else [file_key]
    n = raw["files"][keys[0]]["shape"][0]
    t = cell_times_ms(n)
    m = case_series(raw, file_key, variant, cond, kind)
    minj = injected_mass_mg(t)
    pr, tp = peak_ratio(t, m, minj)
    i_pk = int(np.argmax(m))
    unc = []
    for rho in (RHO_HOT, RHO_PRIMARY, RHO_PAPER_15C):
        mm = m * rho / RHO_PRIMARY
        for shape in ("linear", "trapezoid"):
            for shift in (-1, 0, 1):
                unc.append(peak_ratio(t, mm, injected_mass_mg(t, shape, t_soi_ms=shift / FPS * 1e3))[0])
    unc3 = [peak_ratio(t, m * rho / RHO_PRIMARY, injected_mass_mg(t, shape, t_soi_ms=shift / FPS * 1e3),
                       T_LATE_MS)[0] for rho in (RHO_HOT, RHO_PRIMARY, RHO_PAPER_15C)
            for shape in ("linear", "trapezoid") for shift in (-1, 0, 1)]
    pr3, tp3 = peak_ratio(t, m, minj, T_LATE_MS)
    out = {"file": "+".join(keys), "variant": variant, "cond": cond, "kind": kind,
           "peak_ratio_late": pr3, "t_peak_ratio_late_ms": tp3, "peak_ratio_late_range": [min(unc3), max(unc3)],
           "peak_ratio": pr, "t_peak_ratio_ms": tp, "peak_ratio_range": [min(unc), max(unc)],
           "m_eoi_mg": _at(t, m, EOI_MS), "ratio_eoi": _at(t, m, EOI_MS) / M_INJ_EOI,
           "m_max_mg": float(m[i_pk]), "t_m_max_ms": float(t[i_pk]),
           "base_mg": float(case_series(raw, file_key, variant, cond, kind, base=False)[BASE].mean()),
           "exceed_interval_ms": _exceed(t, m, minj),
           "pass_one_sided": bool(pr <= 1.0), "pass_within_range": bool(min(unc) <= 1.0),
           "fail_within_range": bool(min(unc) > 1.0)}
    if kind != "uncorr":
        mu = case_series(raw, file_key, variant, None, "uncorr")
        out["a1_over_uncorr_eoi"] = _at(t, m, EOI_MS) / _at(t, mu, EOI_MS)
    if kind != "uncorr" and len(keys) == 1:
        v = raw["files"][file_key]["variants"][variant]
        o = v["conds"][cond]
        k = int(np.argmin(np.abs(t - EOI_MS)))
        nn, ns = np.asarray(v["n_spray_near"]), np.asarray(v["n_spray"])
        fn, fs = np.asarray(o["n_flag_near"]), np.asarray(o["n_flag_spray"])
        sel = t >= T_RATIO_MIN_MS
        with np.errstate(invalid="ignore", divide="ignore"):
            frac_near = np.where(nn > 0, fn / nn, 0.0)
        out.update({
            "theta_c_deg": o["theta_c_deg"], "half_angle_deg": o["half_angle_deg"], "nunes_R": o["nunes_R"],
            "support_tau_meas": o["support"],
            "flag_frac_near_eoi": float(fn[k] / nn[k]) if nn[k] else 0.0,
            "flag_frac_near_max": float(frac_near[sel].max()), "t_flag_frac_near_max_ms": float(t[sel][np.argmax(frac_near[sel])]),
            "flag_frac_spray_eoi": float(fs[k] / ns[k]) if ns[k] else 0.0,
            "flagged_tau_frac_eoi": float(o["sum_tau_meas_flagged"][k] / v["sum_tau_meas"][k]),
            "n_nan_total": int(np.sum(o["n_nan"])),
            "max_tau_meas_eoi": float(v["max_tau_meas"][k]),
        })
        if "n_above_trusted_spray" in o:  # bit 8, reported apart from the invalid flags (bits 1|2|4)
            an, asp = np.asarray(o["n_above_trusted_near"]), np.asarray(o["n_above_trusted_spray"])
            with np.errstate(invalid="ignore", divide="ignore"):
                afn = np.where(nn > 0, an / nn, 0.0)
                afs = np.where(ns > 0, asp / ns, 0.0)
            stt = np.asarray(o["sum_tau_true"])
            out.update({
                "trusted_tau_meas_max": o.get("trusted_tau_meas_max"),
                "above_trusted_frac_near_eoi": float(afn[k]), "above_trusted_frac_near_max": float(afn[sel].max()),
                "t_above_trusted_frac_near_max_ms": float(t[sel][np.argmax(afn[sel])]),
                "above_trusted_frac_spray_eoi": float(afs[k]), "above_trusted_frac_spray_max": float(afs[sel].max()),
                "above_trusted_tau_meas_frac_eoi": float(o["sum_tau_meas_above_trusted"][k] / v["sum_tau_meas"][k]),
                "above_trusted_tau_true_frac_eoi": float(o["sum_tau_true_above_trusted"][k] / stt[k]),
            })
    return out


def apparent_roi(t, m, n_smooth: int = ROI_SMOOTH_CELLS) -> np.ndarray:
    """dm/dt [mg/ms]: np.gradient(m, t), then a centred moving average over n_smooth cells (edges: NaN)."""
    g = np.gradient(np.asarray(m, dtype=float), np.asarray(t, dtype=float))
    if n_smooth <= 1:
        return g
    if n_smooth % 2 == 0:
        raise ValueError("n_smooth must be odd")
    out = np.full_like(g, np.nan)
    h = n_smooth // 2
    out[h:-h] = np.convolve(g, np.ones(n_smooth) / n_smooth, mode="valid")
    return out


def _integral(t, y, t0, t1) -> float:
    """Trapezoid integral of y over [t0, t1] (end points interpolated)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    inner = (t > t0) & (t < t1)
    tt = np.concatenate([[t0], t[inner], [t1]])
    yy = np.concatenate([[np.interp(t0, t, y)], y[inner], [np.interp(t1, t, y)]])
    return float(np.trapezoid(yy, tt))


def required_mass(t, m, f_inj, t_min_ms: float = T_RATIO_MIN_MS) -> tuple[float, float]:
    """max over t >= t_min of m(t) / f_inj(t), f_inj = normalized cumulative injection shape (0..1)."""
    return peak_ratio(t, m, f_inj, t_min_ms)


def ecn_summary(raw: dict) -> dict:
    """m_inj = ECN ROI (measured total, and scaled to 10 mg) for case (a) and its references."""
    t = cell_times_ms(raw["files"][VIEWS[0]]["shape"][0])
    tr, roi = load_ecn_roi(ECN_ROI_CSV)
    c_roi = roi_cumulative_mg(tr, roi)
    m_tot = float(c_roi[-1])
    shifts = (-1, 0, 1)
    rhos = (RHO_HOT, RHO_PRIMARY, RHO_PAPER_15C)
    kinds = {"a A1": ("a", "a1"), "f uncorrected": (None, "uncorr"), "a A1 supported only": ("a", "a1_supp")}
    out = {"roi_file": ECN_ROI_CSV.name, "roi_total_clipped_mg": m_tot,
           "roi_total_raw_mg": float(np.trapezoid(roi, tr)), "roi_peak_mg_ms": float(roi.max()),
           "t_roi_peak_ms": float(tr[np.argmax(roi)]), "roi_integral_to_eoi_mg": _integral(tr, np.clip(roi, 0, None), 0.0, EOI_MS),
           "roi_mean_0.2_0.7ms": float(np.mean(roi[(tr >= 0.2) & (tr <= 0.7)])),
           "alignment": "ECN ROI time 0 placed at PLV t = 0 (cell 18), as the ramps; SOI shift -1/0/+1 cell",
           "range_def": "rho {0.630, 0.690, 0.6987} x SOI shift {-1, 0, +1} cell",
           "roi_smoothing": f"np.gradient(m, t) then centred moving average over {ROI_SMOOTH_CELLS} cells "
                            f"({ROI_SMOOTH_CELLS / FPS * 1e6:.1f} us); background-subtracted mass, mean of views",
           "cases": {}}
    for label, (cond, kind) in kinds.items():
        m = case_series(raw, VIEWS, "paper", cond, kind)
        res = {}
        for shape in ("ecn_roi", "ecn_roi_10mg"):
            mi = m_inj_mg(t, shape)
            r = {}
            for tag, tmin in (("t0.1", T_RATIO_MIN_MS), ("t0.3", T_LATE_MS)):
                pr, tp = peak_ratio(t, m, mi, tmin)
                rng = [peak_ratio(t, m * rho / RHO_PRIMARY, m_inj_mg(t, shape, sh / FPS * 1e3), tmin)[0]
                       for rho in rhos for sh in shifts]
                r[tag] = {"peak_ratio": pr, "t_ms": tp, "range": [min(rng), max(rng)],
                          "exceed_interval_ms": _exceed(t, m, mi) if tag == "t0.1" else None}
            r["m_eoi_mg"] = _at(t, m, EOI_MS)
            r["m_inj_eoi_mg"] = _at(t, mi, EOI_MS)
            r["ratio_eoi"] = r["m_eoi_mg"] / r["m_inj_eoi_mg"]
            rng = [_at(t, m * rho / RHO_PRIMARY, EOI_MS) / _at(t, m_inj_mg(t, shape, sh / FPS * 1e3), EOI_MS)
                   for rho in rhos for sh in shifts]
            r["ratio_eoi_range"] = [min(rng), max(rng)]
            res[shape] = r
        # required injected mass: max m(t) / f_inj(t), f_inj = normalized cumulative ROI shape
        req = {}
        for tag, tmin in (("t0.1", T_RATIO_MIN_MS), ("t0.3", T_LATE_MS)):
            v, tv = required_mass(t, m, m_inj_mg(t, "ecn_roi_10mg") / 10.0, tmin)
            rng = [required_mass(t, m * rho / RHO_PRIMARY, m_inj_mg(t, "ecn_roi_10mg", sh / FPS * 1e3) / 10.0,
                                 tmin)[0] for rho in rhos for sh in shifts]
            req[tag] = {"mg": v, "t_ms": tv, "range_mg": [min(rng), max(rng)]}
        res["required_mass"] = req
        res["m_max_mg"], res["t_m_max_ms"] = float(m.max()), float(t[np.argmax(m)])
        out["cases"][label] = res
    # C: apparent ROI from the PLV mass (comparison only; NOT an input to the closure test)
    app = {}
    for label, (cond, kind) in (("a A1", ("a", "a1")), ("f uncorrected", (None, "uncorr"))):
        m = case_series(raw, VIEWS, "paper", cond, kind)
        q = apparent_roi(t, m)
        win = (t >= 0.0) & (t <= EOI_MS) & np.isfinite(q)
        i = int(np.argmax(np.where(win, q, -np.inf)))
        plat = (t >= 0.2) & (t <= 0.7)
        qq = np.where(np.isfinite(q), q, 0.0)
        app[label] = {"peak_mg_ms": float(q[i]), "t_peak_ms": float(t[i]),
                      "mean_0.2_0.7ms_mg_ms": float(np.mean(q[plat])),
                      "integral_0_to_eoi_mg": _integral(t, qq, 0.0, EOI_MS),
                      "m_eoi_minus_m0_mg": _at(t, m, EOI_MS) - _at(t, m, 0.0),
                      "ratio_mean_0.2_0.7ms_to_ecn": float(np.mean(q[plat]) / out["roi_mean_0.2_0.7ms"]),
                      "min_after_eoi_mg_ms": float(np.nanmin(q[(t > EOI_MS) & (t <= 2.0)]))}
    out["apparent_roi"] = app
    out["apparent_roi_note"] = ("dm/dt of the imaged liquid mass = injection rate - evaporation rate - rate of "
                                "mass leaving the field of view; comparison only, not an input to the closure test")
    return out


M_INJ_EOI = float(injected_mass_mg(EOI_MS))


CASES = [  # (label, file(s), variant, cond, kind); "views" = mean of 0 and 22.5 deg
    ("f uncorrected", VIEWS, "paper", None, "uncorr"),
    ("a A1", VIEWS, "paper", "a", "a1"),
    ("a A1 supported only", VIEWS, "paper", "a", "a1_supp"),
    ("a A1 full-Q back", VIEWS, "paper", "a", "a1_fullq"),
    ("b edge 3.14 deg", VIEWS, "paper", "b_edge", "a1"),
    ("a A1 0 deg", "p2020_primary", "paper", "a", "a1"),
    ("a A1 22.5 deg", "p2020_ternary", "paper", "a", "a1"),
    ("f uncorrected 0 deg", "p2020_primary", "paper", None, "uncorr"),
    ("f uncorrected 22.5 deg", "p2020_ternary", "paper", None, "uncorr"),
    *[(f"d {d} um (file C)", f"p2020_primary_{d}um", "file", "a", "a1") for d in (6, 8, 10, 12)],
    *[(f"d {d} um (Mie C)", f"p2020_primary_{d}um", "mie", "a", "a1") for d in (6, 8, 10, 12)],
    *[(f"d {d} um uncorrected", f"p2020_primary_{d}um", "file", None, "uncorr") for d in (6, 8, 10, 12)],
    # sensitivity note only, NOT the setup (0 deg view)
    ("not setup: HA 0", "p2020_primary", "paper", "ha0", "a1"),
    ("not setup: HA 5", "p2020_primary", "paper", "ha5", "a1"),
    ("not setup: HA 20", "p2020_primary", "paper", "c", "a1"),
]


def views_agreement(raw: dict, cond: str | None, kind: str) -> dict:
    t = cell_times_ms(raw["files"][VIEWS[0]]["shape"][0])
    ms = np.array([case_series(raw, k, "paper", cond, kind) for k in VIEWS])
    sel = (t >= T_RATIO_MIN_MS) & (t <= 3.0)
    spread = (ms.max(0) - ms.min(0)) / ms.mean(0)
    m_eoi = [_at(t, m, EOI_MS) for m in ms]
    return {"views": list(VIEWS), "kind": kind, "cond": cond, "max_rel_spread_0.1_3ms": float(spread[sel].max()),
            "median_rel_spread_0.1_3ms": float(np.median(spread[sel])), "m_eoi_mg": m_eoi,
            "rel_spread_eoi": (max(m_eoi) - min(m_eoi)) / float(np.mean(m_eoi)),
            "ratio_to_primary_median_0.1_3ms": [float(np.median(m[sel] / ms[0][sel])) for m in ms]}


def summarize(raw: dict) -> dict:
    cases = []
    for label, fk, var, cond, kind in CASES:
        if all(k in raw["files"] for k in ((fk,) if isinstance(fk, str) else fk)):
            cases.append({"label": label, **case_summary(raw, fk, var, cond, kind)})
    files = {k: {kk: v[kk] for kk in ("path", "family", "view", "d_um", "min", "max", "soi_cell_rule")
                 if kk in v} | ({"plv_ratio_to_2020_7um": v["plv_ratio_to_2020_7um"]}
                                if "plv_ratio_to_2020_7um" in v else {})
             | {"nozzle_col": {vn: vv["nozzle_col"] for vn, vv in v["variants"].items()},
                "c_ext_mm2": {vn: vv["c_ext_mm2"] for vn, vv in v["variants"].items()}}
             for k, v in raw["files"].items()}
    views = [views_agreement(raw, c, kd) for c, kd in ((None, "uncorr"), ("a", "a1"))]
    return {"assumptions": {"t0_cell": 18, "fps": FPS, "pixel_mm": PIXEL_MM, "rho_primary": RHO_PRIMARY,
                            "rho_range": [RHO_HOT, RHO_PAPER_15C], "m_inj_mg": 10.0, "dur_us": DUR_HYD_US,
                            "theta_a_deg": THETA_A, "theta_edge_deg": THETA_EDGE, "ratio_t_min_ms": T_RATIO_MIN_MS,
                            "c_ext_paper_mm2": C_EXT_PAPER_MM2, "c_ext_mie_7um_mm2": c_ext_mie_mm2(7.0),
                            "spray_tau": SPRAY_TAU, "views": list(VIEWS),
                            "excluded": {"11.25 deg view": "constant ~33 % lower PLV scale over 0.05-4 ms; "
                                         "processing record unknown (user decision 2026-11-12)",
                                         "7um_angle20 files": "PLV = 1.84051 x 2020 file at every pixel; "
                                         "C_ext unknown -> limitation only (user decision 2026-11-12)"}, "near_nozzle_mm": NEAR_NOZZLE_MM, "base_cells": [1, 15]},
            "domain_b": raw["domain_b"], "files": files, "cases": cases, "views": views, "ecn_roi": ecn_summary(raw)}


# ------------------------------------------------------------------ figures
def figures(raw: dict, summary: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from training.v3.plot_style import PLOT_DPI, PLOT_LINEWIDTH, add_legend, apply_plot_rcparams, style_axis, styled_figure

    apply_plot_rcparams(plt)
    fk = VIEWS
    t = cell_times_ms(raw["files"][VIEWS[0]]["shape"][0])
    mu = case_series(raw, fk, "paper", None, "uncorr")
    ma = case_series(raw, fk, "paper", "a", "a1")
    # band: single views (0, 22.5 deg) x theta_c {1.985, 3.141 deg} x rho {0.630, 0.690}
    band = np.array([case_series(raw, k, "paper", c, "a1", rho) for k in VIEWS for c in ("a", "b_edge")
                     for rho in (RHO_HOT, RHO_PRIMARY)])
    band_u = np.array([case_series(raw, k, "paper", None, "uncorr", rho) for k in VIEWS
                       for rho in (RHO_HOT, RHO_PRIMARY)])
    mi_l, mi_t = injected_mass_mg(t), injected_mass_mg(t, "trapezoid")
    xmax = 4.0
    paths = []

    fig, ax = styled_figure(plt)
    ax.fill_between(t, band.min(0), band.max(0), color="tab:red", alpha=0.25, lw=0, label="A1 views/ρ/θc range")
    ax.fill_between(t, band_u.min(0), band_u.max(0), color="tab:blue", alpha=0.25, lw=0)
    ax.plot(t, mi_l, "k-", lw=PLOT_LINEWIDTH, label="Injected (linear)")
    ax.plot(t, mi_t, "k--", lw=PLOT_LINEWIDTH * 0.7, label="Injected (trapezoid)")
    ax.plot(t, ma, color="tab:red", lw=PLOT_LINEWIDTH, label="A1 corrected (mean of views)")
    ax.plot(t, mu, color="tab:blue", lw=PLOT_LINEWIDTH, label="Uncorrected (mean of views)")
    ax.set_xlim(-0.1, xmax)
    ax.set_ylim(bottom=0)
    style_axis(ax, "Time aSOI, ms", "Liquid mass, mg")
    add_legend(ax, location="upper right")
    p = OUT / "fig_mass_case_a.png"
    fig.savefig(p, dpi=PLOT_DPI)
    plt.close(fig)
    paths.append(p)

    fig, ax = styled_figure(plt)
    sel = t >= T_RATIO_MIN_MS
    nz_l, nz_t = np.where(mi_l > 0, mi_l, np.nan), np.where(mi_t > 0, mi_t, np.nan)
    rb = band / nz_l
    ax.fill_between(t[sel], rb.min(0)[sel], rb.max(0)[sel], color="tab:red", alpha=0.25, lw=0, label="A1 views/ρ/θc range")
    ax.plot(t[sel], (ma / nz_l)[sel], color="tab:red", lw=PLOT_LINEWIDTH, label="A1 corrected")
    ax.plot(t[sel], (ma / nz_t)[sel], color="tab:red", ls="--", lw=PLOT_LINEWIDTH * 0.7, label="A1, trapezoid injection")
    ax.plot(t[sel], (mu / nz_l)[sel], color="tab:blue", lw=PLOT_LINEWIDTH, label="Uncorrected")
    ax.axhline(1.0, color="k", lw=PLOT_LINEWIDTH * 0.7)
    ax.axvline(EOI_MS, color="0.5", ls=":", lw=2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, max(1.2, float(rb.max(0)[sel].max()), float((ma / nz_t)[sel].max())) * 1.05)
    style_axis(ax, "Time aSOI, ms", "m$_{liq}$ / m$_{inj}$, -")
    add_legend(ax, location="upper right")
    p = OUT / "fig_ratio_case_a.png"
    fig.savefig(p, dpi=PLOT_DPI)
    plt.close(fig)
    paths.append(p)

    show = ["f uncorrected", "a A1", "a A1 0 deg", "a A1 22.5 deg", "a A1 supported only", "a A1 full-Q back",
            "b edge 3.14 deg", "d 6 um (file C)", "d 8 um (file C)", "d 10 um (file C)", "d 12 um (file C)"]
    short = {"f uncorrected": "Uncorr.", "a A1": "(a)", "a A1 0 deg": "(a) 0°", "a A1 22.5 deg": "(a) 22.5°",
             "a A1 supported only": "(a) supp.", "a A1 full-Q back": "(a) full Q", "b edge 3.14 deg": "(b) edge",
             "d 6 um (file C)": "6 µm", "d 8 um (file C)": "8 µm", "d 10 um (file C)": "10 µm",
             "d 12 um (file C)": "12 µm"}
    rows = {c["label"]: c for c in summary["cases"]}
    labs = [s for s in show if s in rows]
    y = np.array([rows[s]["peak_ratio"] for s in labs])
    lo = np.array([rows[s]["peak_ratio_range"][0] for s in labs])
    hi = np.array([rows[s]["peak_ratio_range"][1] for s in labs])
    fig, ax = styled_figure(plt)
    x = np.arange(len(labs))
    colors = ["tab:blue" if s == "f uncorrected" else ("0.55" if s.startswith("d ") else "tab:red") for s in labs]
    ax.bar(x, y, color=colors, edgecolor="k", lw=1.5)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor="k", elinewidth=2, capsize=4)
    ax.axhline(1.0, color="k", lw=PLOT_LINEWIDTH * 0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([short[s] for s in labs], rotation=60, ha="right")
    style_axis(ax, "Case", "Peak m$_{liq}$ / m$_{inj}$, -")
    ax.tick_params(axis="x", labelsize=14)
    p = OUT / "fig_peak_ratio_cases.png"
    fig.savefig(p, dpi=PLOT_DPI)
    plt.close(fig)
    paths.append(p)

    # ECN ROI: top cumulative mass, bottom apparent ROI (dm/dt) vs ECN ROI
    from training.v3.plot_style import CM_TO_IN, FIGSIZE_CM

    tr, roi = load_ecn_roi(ECN_ROI_CSV)
    mi_e, mi_e10 = m_inj_mg(t, "ecn_roi"), m_inj_mg(t, "ecn_roi_10mg")
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, constrained_layout=True,
                                   figsize=(FIGSIZE_CM[0] * CM_TO_IN, 2 * FIGSIZE_CM[1] * CM_TO_IN))
    ax1.fill_between(t, band.min(0), band.max(0), color="tab:red", alpha=0.25, lw=0, label="A1 views/ρ/θc range")
    ax1.plot(t, mi_e, "k-", lw=PLOT_LINEWIDTH, label="Injected (ECN ROI, 10.16 mg)")
    ax1.plot(t, mi_e10, "k--", lw=PLOT_LINEWIDTH * 0.7, label="Injected (ECN ROI shape, 10 mg)")
    ax1.plot(t, ma, color="tab:red", lw=PLOT_LINEWIDTH, label="A1 corrected (mean of views)")
    ax1.plot(t, mu, color="tab:blue", lw=PLOT_LINEWIDTH, label="Uncorrected (mean of views)")
    ax1.axvline(EOI_MS, color="0.5", ls=":", lw=2)
    ax1.set_ylim(bottom=0)
    style_axis(ax1, "", "Liquid mass, mg")
    add_legend(ax1, location="lower right")
    ax2.plot(tr, roi, "k-", lw=PLOT_LINEWIDTH, label="ECN ROI (GM tube)")
    ax2.plot(t, apparent_roi(t, ma), color="tab:red", lw=PLOT_LINEWIDTH, label="A1 dm/dt")
    ax2.plot(t, apparent_roi(t, mu), color="tab:blue", lw=PLOT_LINEWIDTH, label="Uncorrected dm/dt")
    ax2.axhline(0.0, color="k", lw=1)
    ax2.axvline(EOI_MS, color="0.5", ls=":", lw=2)
    ax2.set_xlim(-0.1, 1.5)
    style_axis(ax2, "Time aSOI, ms", "Rate, mg/ms")
    add_legend(ax2, location="upper right")
    ax2.text(0.02, 0.04, f"dm/dt: {ROI_SMOOTH_CELLS}-cell moving average ({ROI_SMOOTH_CELLS / FPS * 1e6:.0f} µs)",
             transform=ax2.transAxes, fontsize=13)
    p = OUT / "fig_ecn_roi.png"
    fig.savefig(p, dpi=PLOT_DPI)
    plt.close(fig)
    paths.append(p)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "g3_mass_raw.json"
    if a.plot_only:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        raw = run_all()
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
    summary = summarize(raw)
    (OUT / "g3_mass_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for p in figures(raw, summary):
        print("figure", p)
    for c in summary["cases"]:
        print(f"{c['label']:32s} peak {c['peak_ratio']:.3f} @ {c['t_peak_ratio_ms']:.3f} ms "
              f"[{c['peak_ratio_range'][0]:.3f}, {c['peak_ratio_range'][1]:.3f}]  m_EOI {c['m_eoi_mg']:.2f} mg")
    e = summary["ecn_roi"]
    print(f"ECN ROI total {e['roi_total_clipped_mg']:.3f} mg (clipped), peak {e['roi_peak_mg_ms']:.2f} mg/ms")
    for lab, c in e["cases"].items():
        for shape in ("ecn_roi", "ecn_roi_10mg"):
            r = c[shape]
            print(f"{lab:22s} {shape:13s} max t>=0.1 {r['t0.1']['peak_ratio']:.3f} @ {r['t0.1']['t_ms']:.3f} "
                  f"[{r['t0.1']['range'][0]:.3f}, {r['t0.1']['range'][1]:.3f}]  t>=0.3 {r['t0.3']['peak_ratio']:.3f} "
                  f"@ {r['t0.3']['t_ms']:.3f}  EOI {r['ratio_eoi']:.3f}")
        q = c["required_mass"]["t0.1"]
        print(f"{lab:22s} required mass {q['mg']:.2f} mg @ {q['t_ms']:.3f} [{q['range_mg'][0]:.2f}, {q['range_mg'][1]:.2f}]")
    for lab, a in e["apparent_roi"].items():
        print(f"apparent ROI {lab:14s} peak {a['peak_mg_ms']:.2f} @ {a['t_peak_ms']:.3f} ms, "
              f"mean 0.2-0.7 {a['mean_0.2_0.7ms_mg_ms']:.2f}, integral to EOI {a['integral_0_to_eoi_mg']:.2f} mg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
