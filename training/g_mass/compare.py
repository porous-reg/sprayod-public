"""Mass closure for the Spray G conditions G, G2, G3, G3HT (iso-octane, Hwang et al. 2020) with G3 case (a).

    python -m training.g_mass.compare              # process PLVF files (cached per file), JSON + figure
    python -m training.g_mass.compare --plot-only  # summary + figure from the saved raw JSON

Settings = G3 case (a) of training.g3_mass.run: HA 10 deg, theta_c 1.985 deg, d 7 um, C_ext 72.70e-6 mm2,
rho 0.690 mg/mm3, views primary (0 deg) and ternary (22.5 deg) averaged, m_inj = ECN ROI (10.165 mg), ROI
time 0 at PLV t = 0 (cell 18), range = rho {0.630, 0.690, 0.6987} x SOI {-1, 0, +1} cell.

d scan: the measured tau stays fixed (tau = PLV_7um * C_paper / v_7). For each d, A1 runs with Condition(d)
and tau_true goes back to PLV with C_ext(d): "mie" = sprayod Mie Q_ext(d) * pi d^2 / 4 (the run.py "mie"
variant), "paper_q" = constant Q of the paper (C_paper * (d / 7)^2; equals the nominal case at 7 um).

Writes training/results/g3_mass/ (git-ignored): g_conditions_raw.json, g_conditions_summary.json,
fig_g_conditions.png; per-file cache in cache_g/.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from sprayod.engine import Corrector
from training.g3_mass import (C_EXT_PAPER_MM2, D_PAPER_UM, FPS, RHO_HOT, RHO_PAPER_15C, RHO_PRIMARY, T0_CELL,
                              T_RATIO_MIN_MS, c_ext_mie_mm2, cell_times_ms, droplet_volume_mm3, mass_mg, peak_ratio,
                              soi_cell)
from training.g3_mass import run as g3

DATA_ROOT = Path(r"B:\Research\ML_Data\iso-octane")
OUT = g3.OUT
CACHE = OUT / "cache_g"
CONDITIONS = {"G (unidentified)": "G", "G2": "G2", "G3": "G3", "G3HT": "G3HT"}  # label -> folder
VIEW_DIRS = ("primary", "ternary")  # 0 and 22.5 deg, as run.VIEWS for G3
D_SCAN = tuple(np.round(np.arange(5.0, 9.01, 0.5), 2).tolist())
RHOS = (RHO_HOT, RHO_PRIMARY, RHO_PAPER_15C)
SHIFTS = (-1, 0, 1)
T_EARLY = (0.2, 0.3)
KEEP = ("sum_tau_true", "sum_tau_true_above_trusted", "sum_tau_true_supp", "n_flag_spray", "n_above_trusted_spray")


# ------------------------------------------------------------------ pure helpers
def c_back_mm2(d_um: float, method: str) -> float:
    """C_ext used to turn tau_true back into PLV at droplet diameter d."""
    if method == "mie":
        return c_ext_mie_mm2(d_um)
    if method == "paper_q":
        return C_EXT_PAPER_MM2 * (d_um / D_PAPER_UM) ** 2
    raise ValueError(f"unknown method {method!r}")


def mass_from_tau_sum(sum_tau, d_um: float, c_ext_mm2: float, rho: float = RHO_PRIMARY) -> np.ndarray:
    """Background-subtracted liquid mass [mg] from per-cell tau sums: rho * A_px * (S - S_base) * v_d / C_ext."""
    s = np.asarray(sum_tau, dtype=float)
    s = s - s[g3.BASE].mean()
    return mass_mg(s * droplet_volume_mm3(d_um) / c_ext_mm2, rho)


def crossings(x, y, target: float = 1.0) -> list[float]:
    """All x where the piecewise-linear y(x) crosses target (linear interpolation; exact hits included once)."""
    x, y = np.asarray(x, float), np.asarray(y, float) - target
    out = []
    for i in range(len(x) - 1):
        a, b = y[i], y[i + 1]
        if a == 0:
            out.append(float(x[i]))
        elif a * b < 0:
            out.append(float(x[i] + (x[i + 1] - x[i]) * a / (a - b)))
    if len(y) and y[-1] == 0:
        out.append(float(x[-1]))
    return out


def ratio_at(t, m, mi, t_q: float) -> float:
    return float(np.interp(t_q, t, m) / np.interp(t_q, t, mi))


# ------------------------------------------------------------------ data
def time_axis_check(folder: str, view: str) -> dict:
    """liquid_2e-4.mat column 1 = time [ms]; compare with cell_times_ms (cell 18 = 0, 1/67,200 s)."""
    m = sio.loadmat(str(DATA_ROOT / folder / view / "liquid_2e-4.mat"))
    t = np.asarray(m["spray1"], dtype=float)[:, 0]
    ref = cell_times_ms(t.size)
    return {"n": int(t.size), "t0_cell": int(np.argmin(np.abs(t))), "dt_ms": float(np.median(np.diff(t))),
            "max_abs_diff_to_g3_axis_ms": float(np.max(np.abs(t - ref))),
            "matches_g3": bool(t.size == 400 and np.allclose(t, ref, atol=1e-9))}


def process_view(folder: str, view: str, corr: Corrector) -> dict:
    path = DATA_ROOT / folder / view / "PLVF.mat"
    stack = g3.load_plv(path)
    tot = stack.sum(axis=(1, 2), dtype=np.float64)
    entry = {"path": str(path), "shape": list(stack.shape), "soi_cell_rule": soi_cell(tot, g3.BASE),
             "sum_plv": tot.tolist(), "time_axis": time_axis_check(folder, view), "d": {},
             "model_sha256": corr.model_sha256, "card_sha256": corr.card_sha256, "d_scan": list(D_SCAN)}
    v7 = droplet_volume_mm3(D_PAPER_UM)
    for d in D_SCAN:
        t0 = time.time()
        # same measured tau for every d: tau = PLV_7 * C_paper / v_7 = PLV_7 * c / v_d with c below
        o = g3.process(stack, C_EXT_PAPER_MM2 * droplet_volume_mm3(d) / v7, d, {"a": (10.0, g3.THETA_A)}, corr)
        if d == D_PAPER_UM:
            entry["sum_tau_meas"] = np.asarray(o["sum_tau_meas"]).tolist()
            entry["n_spray"] = np.asarray(o["n_spray"]).tolist()
            entry["nozzle_col"] = o["nozzle_col"]
            entry["support"] = o["conds"]["a"]["support"]
        entry["d"][str(d)] = {k: np.asarray(o["conds"]["a"][k]).tolist() for k in KEEP}
        entry["d"][str(d)]["support"] = o["conds"]["a"]["support"]
        print(f"    d {d:4.1f} um done in {time.time() - t0:.0f} s (free {g3.free_gb():.1f} GB)", flush=True)
    del stack
    gc.collect()
    return entry


def secondary_sum(folder: str) -> list[float]:
    stack = g3.load_plv(DATA_ROOT / folder / "secondary" / "PLVF.mat")
    tot = stack.sum(axis=(1, 2), dtype=np.float64).tolist()
    del stack
    gc.collect()
    return tot


def run_all() -> dict:
    corr = Corrector()
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "model_sha256": corr.model_sha256,
                    "card_sha256": corr.card_sha256}, "conditions": {}}
    for label, folder in CONDITIONS.items():
        rc = {"folder": folder, "views": {}}
        for view in VIEW_DIRS:
            cf = CACHE / f"{folder}_{view}.json"
            if cf.exists():
                e = json.loads(cf.read_text(encoding="utf-8"))
                if (e.get("model_sha256"), e.get("card_sha256"), e.get("d_scan")) == (
                        corr.model_sha256, corr.card_sha256, list(D_SCAN)):
                    rc["views"][view] = e
                    print(f"[{folder}/{view}] cached", flush=True)
                    continue
            print(f"[{folder}/{view}] processing (free {g3.free_gb():.1f} GB)", flush=True)
            e = process_view(folder, view, corr)
            cf.write_text(json.dumps(e), encoding="utf-8")
            rc["views"][view] = e
        cf = CACHE / f"{folder}_secondary_sum.json"
        if cf.exists():
            rc["secondary_sum_plv"] = json.loads(cf.read_text(encoding="utf-8"))
        else:
            print(f"[{folder}/secondary] PLV sum only", flush=True)
            rc["secondary_sum_plv"] = secondary_sum(folder)
            cf.write_text(json.dumps(rc["secondary_sum_plv"]), encoding="utf-8")
        rc["secondary_time_axis"] = time_axis_check(folder, "secondary")
        raw["conditions"][label] = rc
    raw["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return raw


# ------------------------------------------------------------------ analysis
def series(rc: dict, kind: str, d: float = D_PAPER_UM, method: str = "paper_q", rho: float = RHO_PRIMARY,
           view: str | None = None) -> np.ndarray:
    """Mass [mg] per cell, mean of the two views (or one view). kind 'a1' or 'uncorr'."""
    views = [view] if view else list(VIEW_DIRS)
    ms = []
    for v in views:
        e = rc["views"][v]
        if kind == "uncorr":
            ms.append(mass_from_tau_sum(e["sum_tau_meas"], D_PAPER_UM, C_EXT_PAPER_MM2, rho))
        else:
            ms.append(mass_from_tau_sum(e["d"][str(d)]["sum_tau_true"], d, c_back_mm2(d, method), rho))
    return np.mean(ms, axis=0)


def closure(t, m) -> dict:
    """Peak ratios, ranges, EOI and early ratios of mass m (nominal rho) against the ECN ROI m_inj."""
    mi = g3.m_inj_mg(t, "ecn_roi")
    out = {}
    for tag, tmin in (("t0.1", T_RATIO_MIN_MS), ("t0.3", g3.T_LATE_MS)):
        pr, tp = peak_ratio(t, m, mi, tmin)
        rng = [peak_ratio(t, m * rho / RHO_PRIMARY, g3.m_inj_mg(t, "ecn_roi", sh / FPS * 1e3), tmin)[0]
               for rho in RHOS for sh in SHIFTS]
        out[tag] = {"peak_ratio": pr, "t_ms": tp, "range": [min(rng), max(rng)]}
    out["exceed_interval_ms"] = g3._exceed(t, m, mi)
    out["m_eoi_mg"] = g3._at(t, m, g3.EOI_MS)
    out["m_inj_eoi_mg"] = g3._at(t, mi, g3.EOI_MS)
    out["ratio_eoi"] = out["m_eoi_mg"] / out["m_inj_eoi_mg"]
    for tq in T_EARLY:
        out[f"ratio_{tq}ms"] = ratio_at(t, m, mi, tq)
        rng = [ratio_at(t, m * rho / RHO_PRIMARY, g3.m_inj_mg(t, "ecn_roi", sh / FPS * 1e3), tq)
               for rho in RHOS for sh in SHIFTS]
        out[f"ratio_{tq}ms_range"] = [min(rng), max(rng)]
    out["m_max_mg"], out["t_m_max_ms"] = float(m.max()), float(t[np.argmax(m)])
    return out


def summarize_condition(rc: dict) -> dict:
    e0 = rc["views"][VIEW_DIRS[0]]
    t = cell_times_ms(e0["shape"][0])
    k = int(np.argmin(np.abs(t - g3.EOI_MS)))
    ma, mu = series(rc, "a1"), series(rc, "uncorr")
    s = {"files": {}, "a1": closure(t, ma), "uncorr": closure(t, mu)}
    s["a1_over_uncorr_eoi"] = s["a1"]["m_eoi_mg"] / s["uncorr"]["m_eoi_mg"]
    for v in VIEW_DIRS:
        e = rc["views"][v]
        d7 = e["d"][str(D_PAPER_UM)]
        stt, sat = np.asarray(d7["sum_tau_true"]), np.asarray(d7["sum_tau_true_above_trusted"])
        sel = (t >= g3.T_LATE_MS) & (t <= g3.EOI_MS)
        s["files"][v] = {"shape": e["shape"], "soi_cell_rule": e["soi_cell_rule"], "time_axis": e["time_axis"],
                         "nozzle_col": e["nozzle_col"], "support_tau_meas_7um": e["support"],
                         "above_trusted_tau_true_frac_eoi": float(sat[k] / stt[k]),
                         "above_trusted_tau_true_frac_mean_0.3_eoi": float(np.mean(sat[sel] / stt[sel])),
                         "a1_peak_t0.3": closure(t, series(rc, "a1", view=v))["t0.3"]["peak_ratio"]}
    s["above_trusted_tau_true_frac_eoi"] = float(np.mean([s["files"][v]["above_trusted_tau_true_frac_eoi"]
                                                          for v in VIEW_DIRS]))
    s["above_trusted_tau_true_frac_mean_0.3_eoi"] = float(np.mean(
        [s["files"][v]["above_trusted_tau_true_frac_mean_0.3_eoi"] for v in VIEW_DIRS]))
    # view mapping check: projected PLV sums of ternary and secondary relative to primary (0.1-3 ms)
    sel = (t >= T_RATIO_MIN_MS) & (t <= 3.0)
    p = np.asarray(rc["views"]["primary"]["sum_plv"]) - np.mean(np.asarray(rc["views"]["primary"]["sum_plv"])[g3.BASE])
    sel &= p > 0.05 * p.max()
    ratios = {}
    for name, x in (("ternary", rc["views"]["ternary"]["sum_plv"]), ("secondary", rc["secondary_sum_plv"])):
        x = np.asarray(x) - np.mean(np.asarray(x)[g3.BASE])
        r = x[sel] / p[sel]
        ratios[name] = {"median": float(np.median(r)), "p10": float(np.percentile(r, 10)),
                        "p90": float(np.percentile(r, 90))}
    s["plv_sum_ratio_to_primary_0.1_3ms"] = ratios
    s["secondary_soi_cell_rule"] = soi_cell(np.asarray(rc["secondary_sum_plv"]), g3.BASE)
    s["secondary_time_axis"] = rc["secondary_time_axis"]
    # d scan: nominal peak ratio t >= 0.3 ms vs d
    scan = {}
    for method in ("mie", "paper_q"):
        cl = [closure(t, series(rc, "a1", d, method)) for d in D_SCAN]
        r3, r1 = [c["t0.3"]["peak_ratio"] for c in cl], [c["t0.1"]["peak_ratio"] for c in cl]
        scan[method] = {"d_um": list(D_SCAN), "peak_ratio_t0.3": r3, "peak_ratio_t0.1": r1,
                        "closing_d_um_t0.3": crossings(D_SCAN, r3), "monotonic": bool(np.all(np.diff(r3) > 0)),
                        "c_back_mm2": [c_back_mm2(d, method) for d in D_SCAN]}
    s["d_scan"] = scan
    return s


def summarize(raw: dict) -> dict:
    conds = {lab: summarize_condition(rc) for lab, rc in raw["conditions"].items()}
    t = cell_times_ms(400)
    g3r = series(raw["conditions"]["G3"], "a1") / np.where(g3.m_inj_mg(t, "ecn_roi") > 0, g3.m_inj_mg(t, "ecn_roi"), np.nan)
    rel = {}
    for lab, rc in raw["conditions"].items():
        r = series(rc, "a1") / np.where(g3.m_inj_mg(t, "ecn_roi") > 0, g3.m_inj_mg(t, "ecn_roi"), np.nan)
        rel[lab] = {f"{tq}ms": float(np.interp(tq, t, r / g3r)) for tq in (0.15, 0.2, 0.3, 0.5, g3.EOI_MS, 1.0)}
    return {"assumptions": {"settings": "G3 case (a): HA 10 deg, theta_c %.3f deg, d 7 um, C_ext %.2e mm2, rho %.3f, "
                            "views primary+ternary mean, m_inj ECN ROI (measured total), ROI t0 = cell %d"
                            % (g3.THETA_A, C_EXT_PAPER_MM2, RHO_PRIMARY, T0_CELL),
                            "range": "rho {0.630, 0.690, 0.6987} x SOI {-1, 0, +1} cell",
                            "d_scan": "tau fixed from the 7 um file; A1 Condition(d); back with C_ext(d): mie = "
                                      "sprayod Mie, paper_q = C_paper (d/7)^2",
                            "above_trusted": "share of A1 tau_true sum from pixels with tau_meas > 1 (flag bit 8)"},
            "conditions": conds, "a1_ratio_relative_to_g3": rel}


# ------------------------------------------------------------------ figure
def figure(raw: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from training.v3.plot_style import PLOT_DPI, PLOT_LINEWIDTH, add_legend, apply_plot_rcparams, style_axis, styled_figure

    apply_plot_rcparams(plt)
    t = cell_times_ms(400)
    mi = g3.m_inj_mg(t, "ecn_roi")
    nz = np.where(mi > 0, mi, np.nan)
    sel = t >= T_RATIO_MIN_MS
    colors = {"G (unidentified)": "tab:purple", "G2": "tab:blue", "G3": "tab:red", "G3HT": "tab:orange"}
    fig, ax = styled_figure(plt)
    for lab, rc in raw["conditions"].items():
        ax.plot(t[sel], (series(rc, "a1") / nz)[sel], color=colors[lab], lw=PLOT_LINEWIDTH, label=f"{lab} A1")
        ax.plot(t[sel], (series(rc, "uncorr") / nz)[sel], color=colors[lab], ls="--", lw=PLOT_LINEWIDTH * 0.7)
    ax.plot([], [], color="k", ls="--", lw=PLOT_LINEWIDTH * 0.7, label="Uncorrected")
    ax.axhline(1.0, color="k", lw=PLOT_LINEWIDTH * 0.7)
    ax.axvline(g3.EOI_MS, color="0.5", ls=":", lw=2)
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 1.5)
    style_axis(ax, "Time aSOI, ms", "m$_{liq}$ / m$_{inj,ECN}$, -")
    add_legend(ax, location="upper right")
    p = OUT / "fig_g_conditions.png"
    fig.savefig(p, dpi=PLOT_DPI)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "g_conditions_raw.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if a.plot_only else run_all()
    if not a.plot_only:
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
    s = summarize(raw)
    (OUT / "g_conditions_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print("figure", figure(raw))
    for lab, c in s["conditions"].items():
        a1, u = c["a1"], c["uncorr"]
        print(f"{lab:17s} A1 max t>=0.1 {a1['t0.1']['peak_ratio']:.3f}@{a1['t0.1']['t_ms']:.3f} "
              f"[{a1['t0.1']['range'][0]:.3f},{a1['t0.1']['range'][1]:.3f}] t>=0.3 {a1['t0.3']['peak_ratio']:.3f}"
              f"@{a1['t0.3']['t_ms']:.3f} [{a1['t0.3']['range'][0]:.3f},{a1['t0.3']['range'][1]:.3f}] "
              f"EOI A1 {a1['m_eoi_mg']:.2f} ({a1['ratio_eoi']:.3f}) unc {u['m_eoi_mg']:.2f} ({u['ratio_eoi']:.3f}) "
              f"r0.2 {a1['ratio_0.2ms']:.3f} r0.3 {a1['ratio_0.3ms']:.3f} above1 {c['above_trusted_tau_true_frac_eoi']:.3f} "
              f"closing d mie {c['d_scan']['mie']['closing_d_um_t0.3']} paperQ {c['d_scan']['paper_q']['closing_d_um_t0.3']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
