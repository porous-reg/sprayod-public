"""PO1 mass validation: per-cine pass.

One cine -> small per-frame sums for three models (none / nunes / a2), saved as .npz.
Sequence per the Task 3 addendum (spec change log 2026-12-02, controller ruling R1):
provisional I0 (frames 0-2) -> SOI -> final I0 -> drift-corrected tau -> sums.

Result keys (per-frame arrays have length n_frames):
  tau_sum, band_sum, nan_count, excluded, scale, image_nos
  neg_sum: per frame, sum over lit finite pixels of max(-tau_meas, 0) in raw tau units (not x pixel
           area), before any model. Report-only diagnostic of the a2 clamp (tau <= 0 -> 0).
  M_all, M_le1: dicts "none", "nunes:<variant>", "a2:<variant>" -> mass [mm^2 * tau]
  M_gt1_share_a2_base, nozzle_share_a2_base, flag_count_a2_base
  scalars soi, n_i0, n_lit, n_ref, status ("ok" or the reason for exclusion)
"""
from __future__ import annotations

import numpy as np

from sprayod.domain import FLAG_ABOVE_TRUSTED, FLAG_OUT_OF_SUPPORT, Condition, DomainError
from sprayod.io import FrameRange
from sprayod.io.cine import cine_info, image_numbers, load_cine, saturation_level
from sprayod.nunes.ratio import nunes_ratio

from . import HA_DEG, N_EQ, PIXEL_AREA_MM2
from .frames import (NOZZLE_ROWS, band_mask, drift_scale, i0_image, lit_mask, soi_frame,
                     tau_stack, trigger_excluded)

_FLAGS_REAL = FLAG_OUT_OF_SUPPORT | FLAG_ABOVE_TRUSTED
CHUNK_FRAMES = 16


def variants(d_um: float, corr=None) -> dict[str, Condition | None]:
    """Sensitivity conditions around (HA, N_EQ, d). None = outside the validated domain."""
    raw = {
        "base": (HA_DEG, N_EQ, d_um),
        "d0.8": (HA_DEG, N_EQ, d_um * 0.8),
        "d1.2": (HA_DEG, N_EQ, d_um * 1.2),
        "ha-2.5": (HA_DEG - 2.5, N_EQ, d_um),
        "ha+2.5": (HA_DEG + 2.5, N_EQ, d_um),
        "neq0.8": (HA_DEG, N_EQ * 0.8, d_um),
        "neq1.25": (HA_DEG, N_EQ * 1.25, d_um),
    }
    out: dict[str, Condition | None] = {}
    for k, (ha, n, d) in raw.items():
        cond = Condition(ha, n, d)
        ok = ha > 0
        if ok and corr is not None:
            try:
                corr.domain.check(cond)
            except DomainError:
                ok = False
        out[k] = cond if ok else None
    return out


def _load_real(path):
    """(stack raw-BlackLevel float32, camera image numbers, saturation in the same units)."""
    n = int(cine_info(path)["image_count"])
    fr = FrameRange(0, n)
    stack, _ = load_cine(path, fr)
    # saturation_level = WhiteLevel - BlackLevel, the units of load_cine output: no conversion
    return stack, image_numbers(path, fr), float(saturation_level(path))


def _frame_sums(arr, mask=None):
    """float64 per-frame nansum of arr[:, ...] (optionally restricted by a bool mask), no big temporaries."""
    n = arr.shape[0]
    out = np.empty(n, np.float64)
    for t in range(n):
        a = arr[t] if mask is None else arr[t][mask]
        out[t] = np.nansum(a, dtype=np.float64)
    return out


def _neg_sums(tau, lit):
    """Per frame: sum over lit, finite pixels of max(-tau, 0) (NaN pixels drop out of nansum)."""
    out = np.empty(tau.shape[0], np.float64)
    for t in range(tau.shape[0]):
        a = tau[t][lit]
        out[t] = np.nansum(np.maximum(-a, 0.0), dtype=np.float64)
    return out


def _masses(model_tau, le1, nozzle=False):
    """(M_all, M_le1[, nozzle mass]) per frame, NaN pixels excluded."""
    n = model_tau.shape[0]
    m_all = np.empty(n)
    m_le1 = np.empty(n)
    m_noz = np.empty(n)
    for t in range(n):
        a = model_tau[t]
        m_all[t] = np.nansum(a, dtype=np.float64)
        m_le1[t] = np.nansum(a[le1[t]], dtype=np.float64)
        m_noz[t] = np.nansum(a[:NOZZLE_ROWS], dtype=np.float64)
    out = (m_all * PIXEL_AREA_MM2, m_le1 * PIXEL_AREA_MM2)
    return out + (m_noz * PIXEL_AREA_MM2,) if nozzle else out


def _fail(status, **kw):
    return {"status": status, "soi": -1, "n_i0": 0, **kw}


def process_cine(path, d_um: float, corr, loader=_load_real) -> dict:
    """Per-frame sums of one cine. ``loader(path) -> (stack, image_nos, sat)``."""
    stack, nos, sat = loader(path)
    nos = np.asarray(nos)
    try:
        excl = trigger_excluded(nos)
        # R1: provisional I0 = mean of frames 0-2 (the SOI base frames), for the lit mask and SOI
        i0p = stack[0:3].mean(axis=0, dtype=np.float64).astype(np.float32)
        lit = lit_mask(i0p)
        try:
            scale_p, _ = drift_scale(stack, i0p, lit, use=~excl)
        except ValueError:
            return _fail("no reference pixels")
        tau_p, _ = tau_stack(stack, i0p, sat, scale_p, lit)
        totals_p = _frame_sums(tau_p)
        del tau_p
        try:
            soi = soi_frame(totals_p, nos)
        except ValueError as e:
            return _fail(str(e))
        try:
            i0 = i0_image(stack, soi, excl)
        except ValueError as e:
            return _fail(str(e), soi=soi)
        n_i0 = int((~excl[: max(soi - 2, 0)]).sum())
        try:
            scale, ref = drift_scale(stack, i0, lit, use=~excl)
        except ValueError:
            return _fail("no reference pixels", soi=soi, n_i0=n_i0)
        tau, _ = tau_stack(stack, i0, sat, scale, lit)
    finally:
        del stack  # the caller's reference is gone too once we return

    n = tau.shape[0]
    band = band_mask(lit)
    nan_count = np.array([int((np.isnan(tau[t]) & lit).sum()) for t in range(n)])
    res: dict = {
        "status": "ok", "soi": soi, "n_i0": n_i0, "n_lit": int(lit.sum()), "n_ref": int(ref.sum()),
        "image_nos": nos, "excluded": excl, "scale": scale, "nan_count": nan_count,
        "tau_sum": _frame_sums(tau), "band_sum": _frame_sums(tau, band), "neg_sum": _neg_sums(tau, lit),
    }
    le1 = tau <= 1.0  # NaN -> False; 1 byte/pixel
    m_all, m_le1 = {}, {}
    m_all["none"], m_le1["none"] = _masses(tau, le1)
    conds = variants(d_um, corr)
    for name, cond in conds.items():
        if cond is None:
            continue
        R = nunes_ratio(cond.half_angle_deg, cond.n_eq, cond.diameter_um)
        m_all[f"nunes:{name}"] = m_all["none"] / R  # tau_true = tau_meas / R is linear
        m_le1[f"nunes:{name}"] = m_le1["none"] / R
    for name, cond in conds.items():
        if cond is None:
            continue
        r = corr.correct(tau, cond, chunk_frames=CHUNK_FRAMES)
        if name == "base":
            m_all["a2:base"], m_le1["a2:base"], noz = _masses(r.tau_true, le1, nozzle=True)
            res["flag_count_a2_base"] = np.array(
                [int(((r.flags[t] & _FLAGS_REAL) != 0).sum()) for t in range(n)])
            with np.errstate(divide="ignore", invalid="ignore"):
                res["M_gt1_share_a2_base"] = np.where(m_all["a2:base"] != 0,
                                                      1.0 - m_le1["a2:base"] / m_all["a2:base"], 0.0)
                res["nozzle_share_a2_base"] = np.where(m_all["a2:base"] != 0, noz / m_all["a2:base"], 0.0)
        else:
            m_all[f"a2:{name}"], m_le1[f"a2:{name}"] = _masses(r.tau_true, le1)
        del r
    res["M_all"], res["M_le1"] = m_all, m_le1
    del tau, le1
    return res


def save_pass(out_path, result: dict) -> None:
    """Write a result dict to .npz (nested M_* dicts flattened as 'M_all:<key>')."""
    flat = {}
    for k, v in result.items():
        if k in ("M_all", "M_le1"):
            for kk, vv in v.items():
                flat[f"{k}:{kk}"] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    np.savez_compressed(out_path, **flat)


def load_pass(path) -> dict:
    out: dict = {"M_all": {}, "M_le1": {}}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            v = z[k]
            if k.startswith(("M_all:", "M_le1:")):
                a, b = k.split(":", 1)
                out[a][b] = v
            elif k == "status":
                out[k] = str(v)
            elif v.ndim == 0:
                out[k] = v.item()
            else:
                out[k] = v
    if not out["M_all"]:
        out.pop("M_all"), out.pop("M_le1")
    return out
