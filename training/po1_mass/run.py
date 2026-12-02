"""PO1 mass validation: run module (cine pass, pre-registered decision, report-only items, figures).

    python -m training.po1_mass.run --stage dev  [--limit N]        # case 3, uncorrected tau only
    python -m training.po1_mass.run --stage full [--cases 1 2 ...]  # all cines, resumable

``dev`` prints none-only numbers for case 3 and writes nothing (spec section 8).
``full`` checks free RAM, processes every cine without a ``cines/*.npz`` (one cine in memory at a
time), then writes ``po1_result.json`` and the figures under ``training/results/po1_mass/``.
Spec: docs/preregistration/ (redacted copy) (sections 4-6).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
import scipy.io as sio

from training.g3_mass.run import free_gb

from . import (CINE_ROOT, DT_S, PRIMARY, RESULTS_DIR, SMD_UM, SPEC_COMMIT, VIEWS, cine_pass as cp,
               metrics as mt, roi417)
from .frames import (band_mask, drift_scale, eoi_frame, exit_frame, i0_image, lit_mask, soi_frame,
                     tau_stack, trigger_excluded)

SPEC_CHANGE_COMMIT = "6f1a136"
MIN_FREE_GB = 12.0
PLV_MAT = Path(r"<PO1_DATA_ROOT>/8.PLV&Vapor Distribution/Extinction/case2/200bar/000Avg.mat")
ROI_MASS_RATIO = (5.51, 5.41, 5.46)  # 417 ROI injected mass at 100 : 200 : 300 bar (spec section 5)
ALL_CASES = (1, 2, 3, 4, 5)
MODELS = ("none", "nunes", "a2")
MODEL_KEY = {"none": "none", "nunes": "nunes:base", "a2": "a2:base"}
GT1_FLAG = 0.5
SENS_VARIANTS = ("d0.8", "d1.2", "ha+2.5", "neq0.8", "neq1.25")
OUT_OF_DOMAIN = ("ha-2.5",)
SENS_SHIFTS = (-1, 1)
SENS_EXIT = (0.0025, 0.01)
LOADER = cp._load_real  # replaced in tests; looked up at call time

CineRef = namedtuple("CineRef", "case pressure view rep path")
_NAME = re.compile(r"case(\d+)_(\d+)bar_DEG(\d{3})\((\d+)\)\.cine$")


class LowMemory(RuntimeError):
    pass


class StaleCache(RuntimeError):
    pass


_CODE_FILES = ("cine_pass.py", "frames.py", "__init__.py")


def code_sha256() -> str:
    """Hash of the sources that decide the per-cine numbers (not git HEAD: unrelated commits keep the cache)."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for f in _CODE_FILES:
        h.update(f.encode())
        h.update((here / f).read_bytes())
    return h.hexdigest()


def provenance(corr) -> str:
    """JSON string stored in every npz and compared on resume."""
    return json.dumps({"spec_change_commit": SPEC_CHANGE_COMMIT, "model_sha256": corr.model_sha256,
                       "card_sha256": corr.card_sha256, "code_sha256": code_sha256()}, sort_keys=True)


def _stored_provenance(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z["provenance"]) if "provenance" in z.files else None
    except Exception:  # unreadable or partial file: treat as stale
        return None


# ---------------------------------------------------------------- discovery and the per-cine pass
def discover(root=None, cases=None) -> list[CineRef]:
    """CINE_ROOT/case{N}/{P}bar/case{N}_{P}bar_DEG{xxx}({r}).cine, sorted by (case, pressure, view, rep)."""
    root = Path(CINE_ROOT if root is None else root)
    refs = []
    for p in root.glob("case*/*bar/*.cine"):
        m = _NAME.match(p.name)
        if not m:
            continue
        case, pressure, deg, rep = (int(x) for x in m.groups())
        if cases is not None and case not in cases:
            continue
        refs.append(CineRef(case, pressure, deg, rep, p))
    return sorted(refs, key=lambda r: r[:4])


def npz_path(results_dir, ref: CineRef) -> Path:
    return Path(results_dir) / "cines" / f"case{ref.case}_{ref.pressure}bar_DEG{ref.view:03d}_{ref.rep}.npz"


def process_missing(refs, results_dir, corr, min_free_gb=MIN_FREE_GB, log=print) -> tuple[int, int]:
    """Run the pass for every cine without an npz. Returns (processed, skipped). Raises LowMemory."""
    out_dir = Path(results_dir) / "cines"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    t0 = time.time()
    prov = provenance(corr)
    for ref in refs:
        out = npz_path(results_dir, ref)
        if out.exists():
            if _stored_provenance(out) == prov:
                skipped += 1
                continue
            log(f"{out.name}: provenance differs from the current code/model; reprocessing")
        free = free_gb()
        if free < min_free_gb:
            raise LowMemory(f"free RAM {free:.1f} GB < {min_free_gb:g} GB: aborting before "
                            f"{ref.path.name} ({done} cines done; re-run to resume)")
        res = cp.process_cine(ref.path, SMD_UM[ref.pressure], corr, loader=LOADER)
        res["provenance"] = prov
        tmp = out.with_name(out.stem + ".part.npz")
        cp.save_pass(tmp, res)
        os.replace(tmp, out)
        done += 1
        log(f"[{done + skipped}/{len(refs)}] {out.name} status={res['status']} ({time.time() - t0:.0f} s)")
        del res
        gc.collect()
    return done, skipped


def load_conditions(refs, results_dir, prov=None):
    """({(case, pressure): {view: [cine dict]}}, excluded list). Cines without an npz are absent.

    With ``prov`` (see provenance()) an npz made by other code or another model raises StaleCache.
    """
    data: dict = {}
    excluded = []
    for ref in refs:
        p = npz_path(results_dir, ref)
        if not p.exists():
            continue
        c = cp.load_pass(p)
        if prov is not None and c.get("provenance") != prov:
            raise StaleCache(f"{p.name} was made by different code or model; re-run to reprocess it")
        c["_ref"] = ref
        data.setdefault((ref.case, ref.pressure), {}).setdefault(ref.view, []).append(c)
        if c.get("status") != "ok":
            excluded.append({"cine": ref.path.name, "status": str(c.get("status"))})
    return data, excluded


# ---------------------------------------------------------------- dev: uncorrected tau only
def none_pass(path, loader=None) -> dict:
    """Same sequence as cine_pass.process_cine (R1) but only the uncorrected ('none') mass."""
    stack, nos, sat = (loader or LOADER)(path)
    nos = np.asarray(nos)
    try:
        excl = trigger_excluded(nos)
        i0p = stack[0:3].mean(axis=0, dtype=np.float64).astype(np.float32)
        lit = lit_mask(i0p)
        try:
            scale_p, _ = drift_scale(stack, i0p, lit, use=~excl)
        except ValueError:
            return {"status": "no reference pixels", "soi": -1}
        tau_p, _ = tau_stack(stack, i0p, sat, scale_p, lit)
        totals_p = cp._frame_sums(tau_p)
        del tau_p
        try:
            soi = soi_frame(totals_p, nos)
            i0 = i0_image(stack, soi, excl)
        except ValueError as e:
            return {"status": str(e), "soi": -1}
        try:
            scale, ref = drift_scale(stack, i0, lit, use=~excl)
        except ValueError:
            return {"status": "no reference pixels", "soi": soi}
        tau, _ = tau_stack(stack, i0, sat, scale, lit)
    finally:
        del stack
    n = tau.shape[0]
    le1 = tau <= 1.0
    m_all, _ = cp._masses(tau, le1)
    res = {"status": "ok", "soi": soi, "n_lit": int(lit.sum()), "excluded": excl,
           "nan_count": np.array([int((np.isnan(tau[t]) & lit).sum()) for t in range(n)]),
           "tau_sum": cp._frame_sums(tau), "band_sum": cp._frame_sums(tau, band_mask(lit)),
           "M_all": {"none": m_all}}
    del tau, le1
    return res


def run_dev(root=None, results_dir=None, limit=None, log=print) -> list[str]:
    """Case 3, uncorrected tau only: per-cine soi / EOI / X / nan share and the none-only windows."""
    refs = discover(root, cases=[3])
    if limit is not None:
        refs = refs[: int(limit)]
    lines: list[str] = []

    def out(s):
        lines.append(s)
        log(s)

    widths = {p: roi417.width_for(p) for p in sorted({r.pressure for r in refs})}
    data: dict = {}
    for ref in refs:
        res = none_pass(ref.path, loader=LOADER)
        name = ref.path.name
        if res["status"] != "ok":
            out(f"{name}: excluded ({res['status']})")
        else:
            soi = res["soi"]
            eoi = soi + eoi_frame(0, widths[ref.pressure])
            x = exit_frame(res["band_sum"], res["tau_sum"], soi)
            nan_share = float(np.mean(res["nan_count"][soi:x] / max(res["n_lit"], 1))) if x > soi else 0.0
            out(f"{name}: soi={soi} EOI={eoi} X={x} nan_share={nan_share:.2e}")
        data.setdefault(ref.pressure, {}).setdefault(ref.view, []).append(res)
    for p, cond in sorted(data.items()):
        r1 = mt.p1(cond, "none")
        r2 = mt.p2(cond, "none", width_us=widths[p])
        out(f"case3 {p} bar none-only: P1 status={r1['status']} S1={_f(r1['S1'])} N1={_f(r1['N1'])} "
            f"W1={r1.get('W1')} X={r1.get('X')} views={r1.get('n_views')} shots={r1.get('n_shots')} "
            f"{r1.get('reason', '')}")
        out(f"case3 {p} bar none-only: P2 status={r2['status']} G={_f(r2['G'])} n2={_f(r2['n2'])} "
            f"W2={r2.get('W2')} {r2.get('reason', '')}")
    return lines


def _f(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.4g}"


# ---------------------------------------------------------------- shared helpers
def cond_name(key) -> str:
    return f"case{key[0]}_{key[1]}bar"


def _arrays(cond_data, fn):
    """{view: shots x frames array aligned at SOI}; fn(cine) -> per-frame array or None to skip."""
    out = {}
    for v, cines in cond_data.items():
        rows, starts = [], []
        for c in cines:
            if c.get("status") != "ok":
                continue
            a = fn(c)
            if a is None:
                continue
            rows.append(a)
            starts.append(int(c["soi"]))
        if rows:
            out[v] = mt.align(rows, starts)
    return out


def aligned_mass(cond_data, key):
    """Background-subtracted mass of one model key, aligned at SOI (shot rows per view)."""
    def fn(c):
        if key not in c["M_all"]:
            return None
        return mt.background_subtract(c["M_all"][key], c["soi"], c["excluded"])
    return _arrays(cond_data, fn)


def _rows(arrs):
    return mt.align([r for a in arrs.values() for r in a], [0] * sum(a.shape[0] for a in arrs.values()))


def windows(cond_data, width_us, exit_thr=0.005) -> dict:
    """X, W1 and W2 (aligned frames, shift 0) from the ok cines, independent of the 10-view gate."""
    xs = [exit_frame(c["band_sum"], c["tau_sum"], int(c["soi"]), thr=exit_thr) - int(c["soi"])
          for cines in cond_data.values() for c in cines if c.get("status") == "ok"]
    if not xs:
        return {"X": None, "W1": None, "W2": None}
    x = int(math.floor(float(np.median(xs))))
    eoi = eoi_frame(0, width_us)
    return {"X": x, "W1": (mt.W1_START, x - 1), "W2": (eoi + 1, x - 1), "eoi_rel": eoi}


def _w1_mean(a, w1):
    """Mean over the W1 frames of a 1-D array (NaN-aware); None if the window is empty."""
    if w1 is None or w1[1] < w1[0]:
        return None
    seg = np.asarray(a, float)[w1[0]: w1[1] + 1]
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if seg.size else None


def json_clean(o):
    if isinstance(o, dict):
        return {str(k): json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return str(o)
    return o


# ---------------------------------------------------------------- decision and sensitivity
def evaluate(cond_data_by_cond, widths, models=MODELS, variant="base", soi_shift=0, exit_thr=0.005) -> dict:
    """{(case, p): {"p1": {model: result}, "p2": {model: result}}}."""
    res = {}
    for key, cd in cond_data_by_cond.items():
        w = widths[key[1]]
        res[key] = {
            "p1": {m: mt.p1(cd, m, variant, soi_shift, exit_thr) for m in models},
            "p2": {m: mt.p2(cd, m, variant, soi_shift, exit_thr, width_us=w) for m in models},
        }
    return res


def _decision_block(res, primary_res) -> dict:
    d = mt.decide(primary_res)
    vs = mt.a2_vs_nunes(primary_res)
    conds = {}
    for key, r in primary_res.items():
        p2 = {m: dict(v) for m, v in r["p2"].items()}
        p2["a2"]["n2_a2"] = p2["a2"]["n2"]  # R7: the pass limit uses n2 of none; n2 of a2 is report-only
        conds[cond_name(key)] = {"p1": r["p1"], "p2": p2, "judge_p1": d["p1"][key], "judge_p2": d["p2"][key]}
    return {"verdict": d["verdict"], "n_det_p1": d["n_det_p1"], "n_det_p2": d["n_det_p2"],
            "a2_vs_nunes": vs, "p2_pass_limit_noise": "n2 of none (ruling R7)", "conditions": conds}


def _sens_cond(r, key, d) -> dict:
    a1, n1, a2, n2 = r["p1"]["a2"], r["p1"]["none"], r["p2"]["a2"], r["p2"]["none"]
    return {"p1": {**d["p1"][key], "S1_none": n1["S1"], "S1_a2": a1["S1"], "N1": n1["N1"],
                   "status_a2": a1["status"]},
            "p2": {**d["p2"][key], "G_none": n2["G"], "G_a2": a2["G"], "n2": n2["n2"],
                   "status_a2": a2["status"]}}


def sensitivity(primary_data, widths, base_verdict) -> dict:
    scen = [(v, dict(variant=v)) for v in SENS_VARIANTS]
    scen += [(f"soi_shift{s:+d}", dict(soi_shift=s)) for s in SENS_SHIFTS]
    scen += [(f"exit_thr{t:g}", dict(exit_thr=t)) for t in SENS_EXIT]
    out = []
    for name, kw in scen:
        res = evaluate(primary_data, widths, models=("none", "a2"), **kw)
        d = mt.decide(res)
        out.append({"name": name, "settings": kw, "verdict": d["verdict"],
                    "conclusion_flips": d["verdict"] != base_verdict,
                    "conditions": {cond_name(k): _sens_cond(r, k, d) for k, r in res.items()}})
    flips = [s["name"] for s in out if s["conclusion_flips"]]
    return {"base_verdict": base_verdict, "scenarios": out, "out_of_domain": list(OUT_OF_DOMAIN),
            "conclusion_flips": bool(flips), "flipping_scenarios": flips,
            "note": "ha-2.5 (HA = -0.2 deg) is outside the domain; N_eq variants beyond 1-8 report 'out of domain'"}


# ---------------------------------------------------------------- report-only items
def pressure_ratio(primary_data, widths) -> dict:
    """S1: M_a2(t0) (t0 = first W2 frame), normalised to the mean of the three pressures, vs 5.51:5.41:5.46."""
    ps = [100, 200, 300]
    if not all((PRIMARY["case"], p) in primary_data for p in ps):
        return {"status": "not computable: needs case 2 at 100, 200 and 300 bar"}
    vals = []
    for p in ps:
        rows = _rows(aligned_mass(primary_data[(PRIMARY["case"], p)], MODEL_KEY["a2"]))
        t0 = eoi_frame(0, widths[p]) + 1
        vals.append(float(np.nanmean(rows[:, t0])) if rows.size and t0 < rows.shape[1] else float("nan"))
    m = np.array(vals)
    roi = np.array(ROI_MASS_RATIO) / np.mean(ROI_MASS_RATIO)
    mn = m / np.nanmean(m)
    return {"status": "ok", "pressures": ps, "m_a2_t0": vals, "m_a2_normalised": mn.tolist(),
            "roi_mass_ratio": list(ROI_MASS_RATIO), "roi_normalised": roi.tolist(),
            "ratio": (mn / roi).tolist(),
            "note": "ratio = (M_a2 normalised) / (417 ROI normalised); 1 means the same pressure ratio"}


def shape_corr(cond_data, pressure, width_us, cum_fn=None) -> dict:
    """S2: corr of M_a2(t)/M_a2(EOI) with the normalised cumulative 417 ROI over SOI..EOI at shifts -1/0/+1."""
    cum_fn = cum_fn or roi417.cumulative_at
    rows = _rows(aligned_mass(cond_data, MODEL_KEY["a2"]))
    note = "inside the first frames of the injection tau > 1 near the nozzle is outside the model support"
    eoi = eoi_frame(0, width_us)
    if not rows.size or eoi >= rows.shape[1]:
        return {"status": "not computable: no frames up to EOI", "note": note}
    m = np.nanmean(rows, axis=0)[: eoi + 1]
    if not m[-1] > 0:
        return {"status": "not computable: M(EOI) <= 0", "note": note}
    y = m / m[-1]
    corr = {}
    for s in (-1, 0, 1):
        t = (np.arange(eoi + 1) - s) * DT_S  # ROI start = SOI frame + s
        c = np.asarray(cum_fn(pressure, t), float)
        c = c / float(np.asarray(cum_fn(pressure, np.array([(eoi - s) * DT_S])))[0])
        corr[str(s)] = float(np.corrcoef(y, c)[0, 1]) if np.std(c) > 0 and np.std(y) > 0 else None
    return {"status": "ok", "corr": corr, "eoi_rel": eoi, "n_frames": eoi + 1, "note": note}


def tau_frame(path, soi, frame, loader=None):
    """Background-free tau map (R1 sequence) of one frame; None if the frame does not exist."""
    stack, nos, sat = (loader or LOADER)(path)
    try:
        if not 0 <= frame < stack.shape[0]:
            return None
        excl = trigger_excluded(nos)
        lit = lit_mask(stack[0:3].mean(axis=0, dtype=np.float64).astype(np.float32))
        i0 = i0_image(stack, soi, excl)
        scale, _ = drift_scale(stack, i0, lit, use=~excl)
        tau, _ = tau_stack(stack[frame: frame + 1], i0, sat, scale[frame: frame + 1], lit)
        return tau[0]
    finally:
        del stack


def avg_plv_check(cines, k_frame, mat_path=PLV_MAT, loader=None) -> dict:
    """Pipeline check vs the lab avg_plv (case 2, 200 bar, DEG000): Pearson r and ratio of sums.

    avg_plv is a 1 x 70 cell of 512 x 512 float32 frames (fps 17000, inj_start 8, 1-based). The time
    column of ``penetration`` is 0 at row inj_start - 1, so lab frame index = inj_start - 1 + k, with k
    the frame after our SOI. Our map = mean tau_meas (none) of the DEG000 cines at SOI + k.
    """
    try:
        m = sio.loadmat(str(mat_path))
        lab, inj, fps = m["avg_plv"], int(round(float(m["inj_start"].ravel()[0]))), float(m["fps"].ravel()[0])
    except Exception as e:  # missing file or variable
        return {"status": f"not determinable: avg_plv file or variables unreadable ({type(e).__name__}: {e})"}
    if abs(fps - 1.0 / DT_S) > 1.0:
        return {"status": f"not determinable: avg_plv fps {fps} != {1.0 / DT_S:.0f}"}
    if "penetration" in m:
        t = np.asarray(m["penetration"])[:, 0]
        if int(np.argmin(np.abs(t))) != inj - 1:
            return {"status": "not determinable: time zero of penetration does not match inj_start"}
    j = inj - 1 + int(k_frame)
    if not 0 <= j < lab.shape[1]:
        return {"status": f"not determinable: lab frame index {j} outside 0..{lab.shape[1] - 1}"}
    ok = [c for c in cines if c.get("status") == "ok"]
    maps = [tau_frame(c["_ref"].path, int(c["soi"]), int(c["soi"]) + int(k_frame), loader) for c in ok]
    maps = [a for a in maps if a is not None]
    if not maps:
        return {"status": "not determinable: no ok DEG000 cine with that frame"}
    ours = np.nanmean(np.stack(maps), axis=0)
    lab_map = np.asarray(lab[0, j], dtype=np.float64)
    if lab_map.shape != ours.shape:
        return {"status": f"not determinable: shape {lab_map.shape} != {ours.shape}"}
    mask = np.isfinite(ours)
    a, b = ours[mask].astype(np.float64), lab_map[mask]
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    return {"status": "ok", "k_frame": int(k_frame), "lab_frame_index": j, "n_cines": len(maps),
            "n_pixels": int(mask.sum()), "pearson_r": r,
            "ratio_of_sums": float(a.sum() / b.sum()) if b.sum() != 0 else None,
            "frame_zero_source": "inj_start and penetration time column (SOI-aligned; lab and our SOI may differ by a frame)",
            "ratio_note": "not determinable as an absolute check: avg_plv units and constants (C_ext, d) are not stored "
                          "in the file; ratio_of_sums = sum(tau_meas) / sum(avg_plv) over lit pixels"}


def _safe(fn):
    """Report-only items must never block the decision: record the error text instead."""
    try:
        return fn()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def report_only_items(cond_data, widths, per_cond, plv_path, loader=None) -> dict:
    primary = {k: v for k, v in cond_data.items() if _is_primary(k)}
    wins = _safe(lambda: {k: windows(cd, widths[k[1]]) for k, cd in cond_data.items()})
    if "error" in wins:
        err = wins
        return {k: err for k in ("windows", "s1_pressure_ratio", "s2_shape", "tau_gt1_share", "nozzle_share",
                                 "avg_plv_check")} | {"conditions": per_cond, "s3_absolute": "no input (fuel unknown)"}
    tau = _safe(lambda: _tau_share(cond_data, wins))
    noz = _safe(lambda: _nozzle_share(cond_data, wins))
    s2 = _safe(lambda: {cond_name(k): shape_corr(cd, k[1], widths[k[1]]) for k, cd in primary.items()})
    plv = _safe(lambda: _plv(cond_data, wins, plv_path, loader))
    return {"conditions": per_cond, "windows": {cond_name(k): w for k, w in wins.items()},
            "s1_pressure_ratio": _safe(lambda: pressure_ratio(primary, widths)), "s2_shape": s2,
            "s3_absolute": "no input (fuel unknown)", "tau_gt1_share": tau, "nozzle_share": noz,
            "avg_plv_check": plv}


def _tau_share(cond_data, wins):
    tau = {}
    for k, cd in cond_data.items():
        w1 = wins[k]["W1"]
        a = _arrays(cd, lambda c: c["M_gt1_share_a2_base"])
        if a:
            share = _w1_mean(np.nanmean(_rows(a), axis=0), w1)
            tau[cond_name(k)] = {"share": share, "flag_gt_50pct": bool(share is not None and share > GT1_FLAG),
                                 "note": "large contribution from outside the trusted range"
                                 if share is not None and share > GT1_FLAG else ""}
    return tau


def _nozzle_share(cond_data, wins):
    noz = {}
    for k, cd in cond_data.items():
        w1 = wins[k]["W1"]
        nz = _arrays(cd, lambda c: c["nozzle_share_a2_base"])
        noz[cond_name(k)] = {str(v): _w1_mean(np.nanmean(arr, axis=0), w1) for v, arr in sorted(nz.items())}
    return noz


def _plv(cond_data, wins, plv_path, loader):
    plv = {"status": "not determinable: no case 2 / 200 bar / DEG000 data"}
    key = (PRIMARY["case"], 200)
    if key in cond_data and 0 in cond_data[key]:
        w1 = wins[key]["W1"]
        if w1 is None or w1[1] < w1[0]:
            plv = {"status": "not determinable: W1 is empty for case 2 / 200 bar"}
        else:
            plv = avg_plv_check(cond_data[key][0], int(round((w1[0] + w1[1]) / 2)), plv_path, loader)
            plv["w1"] = list(w1)
    return plv


def _is_primary(key) -> bool:
    return key[0] == PRIMARY["case"] and key[1] in PRIMARY["pressures"]


# ---------------------------------------------------------------- figures
def make_figures(primary_data, widths, out_dir) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from training.plot_style import PLOT_DPI, PLOT_LINEWIDTH, add_legend, apply_plot_rcparams, style_axis, styled_figure

    apply_plot_rcparams(plt)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"none": "0.35", "nunes": "tab:blue", "a2": "tab:red"}
    labels = {"none": "none", "nunes": "Nunes", "a2": "a2_mlp"}
    files = []
    for key, cd in sorted(primary_data.items()):
        name = cond_name(key)
        win = windows(cd, widths[key[1]])
        arrs = {m: aligned_mass(cd, MODEL_KEY[m]) for m in MODELS}
        if not arrs["none"]:
            continue
        n = max(a.shape[1] for a in arrs["none"].values())
        stop = min(n, (win["X"] or n) + 3)
        t_us = np.arange(stop) * DT_S * 1e6

        fig, ax = styled_figure(plt)  # P1: CV(t) across the views
        for m in MODELS:
            if len(arrs[m]) < 2:
                continue
            mv = np.full((len(arrs[m]), n), np.nan)
            for i, a in enumerate(arrs[m].values()):
                mv[i, : a.shape[1]] = np.nanmean(a, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cv = np.nanstd(mv, axis=0, ddof=1) / np.nanmean(mv, axis=0)
            ax.plot(t_us, cv[:stop], color=colors[m], lw=PLOT_LINEWIDTH, label=labels[m])
        style_axis(ax, "Time after SOI (\u00b5s)", "CV across views (-)")
        add_legend(ax)
        files.append(_save(fig, out_dir / f"p1_cv_vs_time_{name}.png", plt, PLOT_DPI))

        fig, ax = styled_figure(plt)  # P2: mean mass vs time with the EOI line
        for m in MODELS:
            if arrs[m]:
                ax.plot(t_us, np.nanmean(_rows(arrs[m]), axis=0)[:stop], color=colors[m], lw=PLOT_LINEWIDTH,
                        label=labels[m])
        ax.axvline(win["eoi_rel"] * DT_S * 1e6, color="k", ls="--", lw=2.0, label="EOI")
        style_axis(ax, "Time after SOI (\u00b5s)", "Mass proxy M (mm$^2$)")
        add_legend(ax)
        files.append(_save(fig, out_dir / f"p2_mass_vs_time_{name}.png", plt, PLOT_DPI))

        fig, ax = styled_figure(plt)  # M_v over the views at the W1 median frame
        w1 = win["W1"]
        k = int(round((w1[0] + w1[1]) / 2)) if w1 and w1[1] >= w1[0] else mt.W1_START
        for m in MODELS:
            vs = sorted(arrs[m])
            ys = [float(np.nanmean(arrs[m][v][:, k])) if k < arrs[m][v].shape[1] else np.nan for v in vs]
            ax.plot(vs, ys, "o-", color=colors[m], lw=PLOT_LINEWIDTH, label=labels[m])
        style_axis(ax, "View angle (deg)", "Mass proxy M (mm$^2$)")
        add_legend(ax)
        files.append(_save(fig, out_dir / f"views_mass_{name}.png", plt, PLOT_DPI))
    return files


def _save(fig, path, plt, dpi) -> str:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------- full stage
def get_hashes(corr) -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception as e:  # git missing: the record says so instead of failing the run
        head = f"unavailable ({type(e).__name__})"
    return {"spec_commit": SPEC_COMMIT, "spec_change_commit": SPEC_CHANGE_COMMIT,
            "model_sha256": corr.model_sha256, "card_sha256": corr.card_sha256, "sprayod_head": head}


PRIMARY_KEYS = tuple((PRIMARY["case"], p) for p in PRIMARY["pressures"])


def run_full(cases=None, root=None, results_dir=None, corr=None, plv_path=None, limit=None,
             min_free_gb=MIN_FREE_GB, log=print, overwrite=False) -> Path:
    if limit is not None:
        raise ValueError("--limit is only allowed with --stage dev: a limited run must not write the decision")
    results_dir = Path(RESULTS_DIR if results_dir is None else results_dir)
    out = results_dir / "po1_result.json"
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; pass --overwrite to replace the pre-registered result")
    cases = list(ALL_CASES if cases is None else cases)
    if PRIMARY["case"] not in cases:
        raise ValueError(f"the decision needs case {PRIMARY['case']} in --cases (got {cases})")
    refs = discover(root, cases=cases)
    found = {(r.case, r.pressure) for r in refs}
    missing = [k for k in PRIMARY_KEYS if k not in found]
    if missing:
        raise ValueError(f"no cines found for primary conditions {missing}; refusing to write the decision")
    if corr is None:
        from sprayod.engine import Corrector
        corr = Corrector()
    process_missing(refs, results_dir, corr, min_free_gb=min_free_gb, log=log)
    cond_data, excluded = load_conditions(refs, results_dir, prov=provenance(corr))
    missing = [k for k in PRIMARY_KEYS if k not in cond_data]
    if missing:
        raise ValueError(f"no processed cines for primary conditions {missing}; refusing to write the decision")
    widths = {p: roi417.width_for(p) for p in sorted({k[1] for k in cond_data})}
    primary_data = {k: v for k, v in cond_data.items() if _is_primary(k)}
    other_data = {k: v for k, v in cond_data.items() if not _is_primary(k)}

    res = evaluate(primary_data, widths)
    decision = _decision_block(res, res)  # decide() and a2_vs_nunes() see the primary conditions only
    sens = sensitivity(primary_data, widths, decision["verdict"])
    n_ok = sum(1 for cd in cond_data.values() for cs in cd.values() for c in cs if c.get("status") == "ok")
    n_tot = sum(len(cs) for cd in cond_data.values() for cs in cd.values())
    n_by_cond = {cond_name(k): {str(v): sum(1 for c in cs if c.get("status") == "ok") for v, cs in sorted(cd.items())}
                 for k, cd in sorted(cond_data.items())}
    result = {"spec": "docs/preregistration/ (redacted copy)",
              "hashes": get_hashes(corr), "cases": cases, "views": list(VIEWS),
              "widths_us": {str(p): w for p, w in widths.items()},
              "n_cines": {"ok": n_ok, "excluded": n_tot - n_ok, "total": n_tot},
              "n_ok_by_condition_view": n_by_cond, "excluded": excluded,
              "decision": decision, "sensitivity": sens, "report_only": {"status": "pending"}}
    results_dir.mkdir(parents=True, exist_ok=True)

    def write():
        out.write_text(json.dumps(json_clean(result), indent=2), encoding="utf-8")

    write()  # decision and hashes are on disk before any report-only item can fail
    plv = PLV_MAT if plv_path is None else plv_path

    def per_cond_items():
        per_cond = {}
        for key, r in evaluate(other_data, widths).items():
            per_cond[cond_name(key)] = {
                "p1": r["p1"], "p2": r["p2"],
                "judge_p1": mt.judge_p1(r["p1"]["none"], r["p1"]["a2"]),
                "judge_p2": mt.judge_p2(r["p2"]["none"], r["p2"]["a2"])}
        return per_cond

    result["report_only"] = report_only_items(cond_data, widths, _safe(per_cond_items), plv)
    figs = _safe(lambda: [Path(f).name for f in make_figures(primary_data, widths, results_dir / "figures")])
    result["figures"] = figs
    write()
    log(f"verdict={decision['verdict']}  wrote {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("dev", "full"), required=True)
    ap.add_argument("--cases", type=int, nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing po1_result.json")
    a = ap.parse_args(argv)
    try:
        if a.stage == "dev":
            if a.cases not in (None, [3]):
                print("dev stage uses case 3 only; --cases ignored")
            run_dev(limit=a.limit)
        else:
            run_full(a.cases, limit=a.limit, overwrite=a.overwrite)
    except (LowMemory, StaleCache, FileExistsError, ValueError) as e:
        print(f"ABORT: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
