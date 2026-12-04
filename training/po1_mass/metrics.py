"""PO1 mass validation: metrics (P1, P2) and the frozen overall decision.

Spec section 4 is the authority; thresholds are verbatim in the Task 4 addendum.
Input per condition: ``cond_data = {view: [cine dict from cine_pass.process_cine / load_pass]}``.
Cines with status != "ok" are dropped from every metric and counted.

Window coordinates are "aligned" frames: frame 0 = SOI + soi_shift of each shot. X (exit) is
measured against the unshifted SOI, so the window end in aligned frames is X - soi_shift;
W1 starts at 3 and EOI_rel = ceil(width / dt) in aligned frames (the shift moves SOI, hence the
windows, but not the background or I0).
"""
from __future__ import annotations

import functools
import math
import warnings
from collections import Counter

import numpy as np

from .frames import eoi_frame, exit_frame

MIN_VIEWS = 10
W1_START = 3
S1_MIN, S1_NOISE_FACTOR, P1_PASS_FRAC = 0.02, 2.0, 0.8
G_MIN, G_NOISE_FACTOR, G_PASS_FLOOR, G_PASS_NOISE = 0.05, 3.0, 0.02, 2.0
W2_MIN_FRAMES = 3
MODEL_ALIASES = {"a2_mlp": "a2"}
MODELS = ("none", "nunes", "a2")


def background_subtract(M, soi, excluded=None) -> np.ndarray:
    """M minus the mean of the frames k < soi that are not excluded."""
    M = np.asarray(M, dtype=float)
    keep = np.ones(M.shape[0], bool) if excluded is None else ~np.asarray(excluded, dtype=bool)
    keep[int(soi):] = False
    if not keep.any():
        raise ValueError("no background frames")
    return M - M[keep].mean()


def align(shots, starts) -> np.ndarray:
    """shots x frames; column 0 = frame ``starts[i]`` of shot i; the end is padded with NaN."""
    rows = []
    for a, s in zip(shots, starts):
        a = np.asarray(a, dtype=float)
        s = int(s)
        rows.append(np.concatenate([np.full(-s, np.nan), a]) if s < 0 else a[s:])
    n = max((len(r) for r in rows), default=0)
    out = np.full((len(rows), n), np.nan)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


def _key(model, variant):
    model = MODEL_ALIASES.get(model, model)
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS} (or a2_mlp)")
    return "none" if model == "none" else f"{model}:{variant}"


def _collect(cond_data, model, variant, soi_shift, exit_thr):
    """Aligned per-view shot arrays, X, counts. Returns (info, None) or (None, early result)."""
    key = _key(model, variant)
    reasons: Counter = Counter()
    views: dict = {}
    xs = []
    n_missing = 0
    for v, cines in cond_data.items():
        for c in cines:
            if c.get("status") != "ok":
                reasons[str(c.get("status"))] += 1
                continue
            soi = int(c["soi"])
            xs.append(exit_frame(c["band_sum"], c["tau_sum"], soi, thr=exit_thr) - soi)
            if key not in c["M_all"]:
                if not any(k.startswith(key.split(":")[0] + ":") for k in c["M_all"]):
                    raise ValueError(f"cine has no mass for model {model!r}")
                n_missing += 1  # the model exists but this variant is out of domain
                continue
            m = background_subtract(c["M_all"][key], soi, c["excluded"])
            views.setdefault(v, []).append((m, soi + int(soi_shift)))
    counts = {"n_excluded": int(sum(reasons.values())), "excluded_reasons": dict(reasons),
              "n_missing": n_missing, "n_views": len(views), "n_shots": int(sum(len(s) for s in views.values()))}
    if n_missing and not views:
        return None, {"status": "out of domain", "reason": f"variant {variant} has no mass", **counts}
    if len(views) < MIN_VIEWS:
        return None, {"status": "indeterminate", "reason": "fewer than 10 views", **counts}
    X = int(math.floor(float(np.median(xs))))
    arr = {v: align([m for m, _ in s], [st for _, st in s]) for v, s in views.items()}
    return {"arr": arr, "X": X, "counts": counts}, None


def _quiet(f):
    """All-NaN / dof RuntimeWarnings are expected at NaN-padded frames."""
    @functools.wraps(f)
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return f(*a, **k)
    return g


@_quiet
def p1(cond_data, model, variant="base", soi_shift=0, exit_thr=0.005) -> dict:
    """Viewpoint consistency numbers S1, N1 for one model (determinacy / pass: judge_p1)."""
    info, early = _collect(cond_data, model, variant, soi_shift, exit_thr)
    if early:
        return {"S1": np.nan, "N1": np.nan, **early}
    X, counts, arr = info["X"], info["counts"], info["arr"]
    lo, hi = W1_START, X - 1 - int(soi_shift)
    base = {"X": X, "W1": (lo, hi), **counts}
    if hi < lo:
        return {"S1": np.nan, "N1": np.nan, "status": "indeterminate", "reason": "W1 empty", **base}
    n = max(a.shape[1] for a in arr.values())
    hi = min(hi, n - 1)
    mv = np.full((len(arr), n), np.nan)
    cv_rep, n_rep = [], []
    for i, a in enumerate(arr.values()):
        mv[i, : a.shape[1]] = np.nanmean(a, axis=0)
        if a.shape[0] >= 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                cv_rep.append(np.nanstd(a, axis=0, ddof=1) / np.nanmean(a, axis=0))
            n_rep.append(a.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.nanstd(mv, axis=0, ddof=1) / np.nanmean(mv, axis=0)
    S1 = float(np.nanmedian(cv[lo:hi + 1]))
    if cv_rep:
        nr = float(np.median(n_rep))
        L = max(len(c) for c in cv_rep)
        stack = np.full((len(cv_rep), L), np.nan)
        for i, c in enumerate(cv_rep):
            stack[i, : len(c)] = c
        N1 = float(np.nanmedian(np.nanmedian(stack, axis=0)[lo:hi + 1]) / math.sqrt(nr))
    else:
        nr, N1 = 0.0, np.nan
    return {"S1": S1, "N1": N1, "n_rep": nr, "status": "ok", "reason": "", **base}


def _bootstrap_g(rows, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, rows.shape[0], size=(n_boot, rows.shape[0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.nanmean(rows[idx], axis=1)  # n_boot x W2
        g = np.nanmax(m / m[:, :1], axis=1) - 1.0
    return float(np.std(g, ddof=1))


@_quiet
def p2(cond_data, model, variant="base", soi_shift=0, exit_thr=0.005, n_boot=1000, seed=0,
       *, width_us) -> dict:
    """Apparent post-EOI increase G and its bootstrap noise n2 for one model."""
    info, early = _collect(cond_data, model, variant, soi_shift, exit_thr)
    if early:
        return {"G": np.nan, "n2": np.nan, **early}
    X, counts, arr = info["X"], info["counts"], info["arr"]
    eoi = eoi_frame(0, width_us)
    lo, hi = eoi + 1, X - 1 - int(soi_shift)
    base = {"X": X, "W2": (lo, hi), "eoi_rel": eoi, **counts}
    if hi - lo + 1 < W2_MIN_FRAMES:
        return {"G": np.nan, "n2": np.nan, "status": "indeterminate", "reason": "W2 < 3 frames", **base}
    rows = align([r for a in arr.values() for r in a], [0] * counts["n_shots"])
    if hi >= rows.shape[1]:
        return {"G": np.nan, "n2": np.nan, "status": "indeterminate", "reason": "W2 < 3 frames", **base}
    w = rows[:, lo:hi + 1]
    m = np.nanmean(w, axis=0)
    if not m[0] > 0:
        return {"G": np.nan, "n2": np.nan, "status": "indeterminate", "reason": "M(t0) <= 0", **base}
    G = float(np.nanmax(m / m[0]) - 1.0)
    return {"G": G, "n2": _bootstrap_g(w, n_boot, seed), "status": "ok", "reason": "", **base}


def _bad(*rs):
    for r in rs:
        if r.get("status") != "ok":
            return r.get("reason") or r.get("status")
    return None


_NOT_FINITE = {"determinate": False, "pass": None, "reason": "a2 value not finite"}


def judge_p1(none_res, a2_res) -> dict:
    why = _bad(none_res, a2_res)
    if why:
        return {"determinate": False, "pass": None, "reason": why}
    if not np.isfinite(a2_res["S1"]):
        return dict(_NOT_FINITE)
    s, n1 = none_res["S1"], none_res["N1"]
    if not np.isfinite(n1):
        return {"determinate": False, "pass": None, "reason": "N1 not computable"}
    if not s >= S1_MIN:
        return {"determinate": False, "pass": None, "reason": f"S1_none < {S1_MIN}"}
    if not s >= S1_NOISE_FACTOR * n1:
        return {"determinate": False, "pass": None, "reason": "S1_none < 2*N1"}
    ok = bool(a2_res["S1"] <= P1_PASS_FRAC * s)
    return {"determinate": True, "pass": ok, "reason": ""}


def judge_p2(none_res, a2_res) -> dict:
    """Determinacy from none; the noise n2 in the pass limit is that of none (same shots)."""
    why = _bad(none_res, a2_res)
    if why:
        return {"determinate": False, "pass": None, "reason": why}
    if not np.isfinite(a2_res["G"]):
        return dict(_NOT_FINITE)
    g, n2 = none_res["G"], none_res["n2"]
    if not g >= G_MIN:
        return {"determinate": False, "pass": None, "reason": f"G_none < {G_MIN}"}
    if not g >= G_NOISE_FACTOR * n2:
        return {"determinate": False, "pass": None, "reason": "G_none < 3*n2"}
    ok = bool(a2_res["G"] <= max(G_PASS_FLOOR, G_PASS_NOISE * n2))
    return {"determinate": True, "pass": ok, "reason": ""}


def decide(results_by_cond) -> dict:
    """results_by_cond = {(case, pressure): {"p1": {"none","nunes","a2"}, "p2": {...}}}, primary only."""
    d1 = {c: judge_p1(r["p1"]["none"], r["p1"]["a2"]) for c, r in results_by_cond.items()}
    d2 = {c: judge_p2(r["p2"]["none"], r["p2"]["a2"]) for c, r in results_by_cond.items()}
    det1 = [c for c, j in d1.items() if j["determinate"]]
    det2 = [c for c, j in d2.items() if j["determinate"]]
    failed = [c for c in det1 if not d1[c]["pass"]] + [c for c in det2 if not d2[c]["pass"]]
    if failed:
        verdict = "fail"
    elif len(det1) >= 2 and len(det2) >= 2:
        verdict = "pass"
    else:
        verdict = "indeterminate"
    return {"verdict": verdict, "p1": d1, "p2": d2, "n_det_p1": len(det1), "n_det_p2": len(det2)}


def a2_vs_nunes(results_by_cond) -> dict:
    """Report-only: determinate primary conditions where a2 beats Nunes (S1 and G smaller).

    A determinate condition whose Nunes value is not finite is not comparable: it is counted in
    ``nunes_not_finite`` and left out of the counts and of the majority.
    """
    d = decide(results_by_cond)
    det1 = [c for c, j in d["p1"].items() if j["determinate"]]
    det2 = [c for c, j in d["p2"].items() if j["determinate"]]
    cmp1 = [c for c in det1 if np.isfinite(results_by_cond[c]["p1"]["nunes"]["S1"])]
    cmp2 = [c for c in det2 if np.isfinite(results_by_cond[c]["p2"]["nunes"]["G"])]
    n1 = sum(results_by_cond[c]["p1"]["a2"]["S1"] < results_by_cond[c]["p1"]["nunes"]["S1"] for c in cmp1)
    n2 = sum(results_by_cond[c]["p2"]["a2"]["G"] < results_by_cond[c]["p2"]["nunes"]["G"] for c in cmp2)
    majority = bool(cmp1 and cmp2 and n1 > len(cmp1) / 2 and n2 > len(cmp2) / 2)
    return {"s1_smaller": int(n1), "n_det_p1": len(det1), "n_comparable_p1": len(cmp1),
            "g_smaller": int(n2), "n_det_p2": len(det2), "n_comparable_p2": len(cmp2),
            "nunes_not_finite": {"p1": len(det1) - len(cmp1), "p2": len(det2) - len(cmp2)},
            "majority": majority}
