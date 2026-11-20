"""SPIKE D (throwaway): MLP + origin line, leave-one-half-angle-out (LAO), Fig-9-style curves.

    python -m training.experiments.spike_d --part cv  [--seeds 1 2 3]
    python -m training.experiments.spike_d --part lao
    python -m training.experiments.spike_d --part plots

Reuses training.experiments.smooth_spike fitters (ET_direct, MLP_a, GP_all) and training.a2.refit
(merged, cv_splits, ratios_for_frame). Origin line (student report rule, applied to raw predictions,
before the [0, 8] clip): m_c = first measured OD (linear interpolation on a 0.01 grid) where the
predicted curve reaches tau_true 0.5; f'(m) = 0.5 * m / m_c for 0 <= m < m_c; unchanged for m >= m_c.
If f(0) >= 0.5 or the curve never reaches 0.5 on [0, 8], the curve is unchanged.
V2c / G data are never read. Writes training/results/experiments/spike_d.json + spike_d_curves.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.experiments import smooth_spike as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "spike_d.json"
CURVES = ROOT / "training" / "results" / "experiments" / "spike_d_curves.npz"
FIG = ROOT / "training" / "results" / "figures"
GRID = np.round(np.arange(0.0, 8.0001, 0.01), 4)
LEVEL = 0.5
TM_BINS = (("0-1", -np.inf, 1.0), ("1-2", 1.0, 2.0), ("2-4", 2.0, 4.0), ("4-6", 4.0, 6.0), ("6-8.5", 6.0, np.inf))
TT_BINS = ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8.01))
LAO_LEVELS = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
BASE_MODELS = ("ET_direct", "MLP_a", "GP_all")


def log(m):
    print(m, flush=True)


# ------------------------------------------------------------------ data
def setup():
    frame, source = S.merged(include_selection=True)
    frame = frame.reset_index(drop=True)
    source = np.asarray(source)
    ratios = S.ratios_for_frame(frame)
    rmap = {tuple(np.round(c, 6)): float(r) for c, r in zip(ratios[S.COND].to_numpy(float), ratios["R"].to_numpy(float))}
    X = frame[S.FEATURES].to_numpy(float)
    R = np.array([rmap[tuple(np.round(c, 6))] for c in X[:, :3]])
    y = frame[S.TARGET].to_numpy(float)
    return frame, source, ratios, rmap, X, R, y


def fitters():
    return {"ET_direct": S.fitter_et, "GP_all": S.fitter_gp, "MLP_a": S.make_fitter_mlp(S.MLP_VARIANTS["MLP_a"])}


def cond_ids(X):
    conds, inv = np.unique(np.round(X[:, :3], 6), axis=0, return_inverse=True)
    return conds, np.asarray(inv).ravel()


# ------------------------------------------------------------------ origin line
def dense(predict, conds, Rc):
    n = len(GRID)
    Xq = np.column_stack([np.repeat(conds, n, axis=0), np.tile(GRID, len(conds))])
    return predict(Xq, np.repeat(Rc, n)).reshape(len(conds), n)


def crossing(curves):
    """m_c per curve: first GRID point where f >= LEVEL, linearly interpolated; nan if none or f(0) >= LEVEL."""
    mc = np.full(len(curves), np.nan)
    for i, f in enumerate(curves):
        j = np.flatnonzero(f >= LEVEL)
        if not j.size or j[0] == 0:
            continue
        j = j[0]
        f0, f1 = f[j - 1], f[j]
        mc[i] = GRID[j - 1] + (LEVEL - f0) / (f1 - f0) * (GRID[j] - GRID[j - 1])
    return mc


def apply_origin(raw, m, mc_rows):
    out = raw.copy()
    k = np.isfinite(mc_rows) & (m < mc_rows)
    out[k] = LEVEL * m[k] / mc_rows[k]
    return out


def origin_curve(curve):
    mc = crossing(curve[None])[0]
    return apply_origin(curve, GRID, np.full(len(GRID), mc)), mc


def predict_both(predict, Xq, Rq):
    """(raw, origin) predictions for rows Xq, plus per-condition dense raw curves and m_c."""
    raw = predict(Xq, Rq)
    conds, inv = cond_ids(Xq)
    Rc = np.empty(len(conds))
    Rc[inv] = Rq
    cur = dense(predict, conds, Rc)
    mc = crossing(cur)
    return raw, apply_origin(raw, Xq[:, 3], mc[inv]), conds, cur, mc


# ------------------------------------------------------------------ metrics
def rmse(a):
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan")


def metrics(y, m, source, pred):
    e = pred - y
    off = source != "csv"
    out = {"overall": rmse(e), "csv": rmse(e[~off]), "offgrid": rmse(e[off])}
    for g, sel in (("csv", ~off), ("off", off)):
        for name, lo, hi in TM_BINS:
            k = sel & (m >= lo) & (m < hi)
            out[f"{g}_tm_{name}"] = rmse(e[k])
        for lo, hi in TT_BINS:
            k = sel & (y >= lo) & (y < hi)
            out[f"{g}_tt_{lo}-{int(hi)}"] = rmse(e[k])
    k0 = (~off) & (m <= 0.05)
    out["origin_bias_csv_tm_le_0.05"] = float(np.mean(e[k0]))
    out["origin_rmse_csv_tm_le_0.05"] = rmse(e[k0])
    out["n_csv_tm_le_0.05"] = int(k0.sum())
    k1 = (~off) & (m <= 0.3)
    out["bias_csv_tm_le_0.3"] = float(np.mean(e[k1]))
    out["n_csv_tm_le_0.3"] = int(k1.sum())
    return out


def cond_equal(y, pred, inv):
    """Report eq. 5: sqrt(mean over conditions of each condition's MSE)."""
    e2 = (pred - y) ** 2
    mse = np.bincount(inv, weights=e2) / np.bincount(inv)
    return float(np.sqrt(mse.mean())), mse


# ------------------------------------------------------------------ task 1: grouped CV
def run_cv(seeds, device, doc, store):
    import torch

    frame, source, ratios, rmap, X, R, y = setup()
    m = X[:, 3]
    fit = fitters()
    al_conds_all, _ = cond_ids(X[source == "AL"])
    doc["cv"] = {"settings": {"rows": len(frame), "conditions": int(frame[S.COND].drop_duplicates().shape[0]),
                              "sources": pd.Series(source).value_counts().to_dict(), "seeds": list(seeds),
                              "folds": "refit.cv_splits(frame, 5, seed); fit seed = split seed + k",
                              "origin": "always applied below m_c (see module doc); grid 0.01"}, "models": {}}
    for name in BASE_MODELS:
        t0 = time.perf_counter()
        res = {name: {}, f"{name}+origin": {}}
        for seed in seeds:
            pr = np.empty(len(frame))
            po = np.empty(len(frame))
            no_cross = 0
            for k, (tr, va) in enumerate(S.cv_splits(frame, 5, seed), start=1):
                kw = {"source": source[tr]} if name.startswith("MLP") else {}
                p, inf = fit[name](frame.iloc[tr].reset_index(drop=True), ratios, seed + k, device, **kw)
                raw, org, conds, cur, mc = predict_both(p, X[va], R[va])
                no_cross += int(np.isnan(mc).sum())
                pr[va], po[va] = np.clip(raw, *S.OD_RANGE), np.clip(org, *S.OD_RANGE)
                if seed == seeds[0]:  # dense OOF curves of the AL conditions in this fold
                    for c, f in zip(conds, cur):
                        if any(np.allclose(c, a) for a in al_conds_all):
                            store[f"cv|{name}|{c[0]:g}|{c[1]:g}|{c[2]:g}"] = f.astype(np.float32)
                if "_gp" in inf:
                    inf.pop("_gp").release()
                torch.cuda.empty_cache()
            res[name][str(seed)] = metrics(y, m, source, pr)
            res[f"{name}+origin"][str(seed)] = metrics(y, m, source, po)
            res[f"{name}+origin"][str(seed)]["n_val_conditions_without_crossing"] = no_cross
            if seed == seeds[0]:
                store[f"cvrows|{name}"] = pr.astype(np.float32)
                store[f"cvrows|{name}+origin"] = po.astype(np.float32)
            log(f"{name} seed {seed}: csv {res[name][str(seed)]['csv']:.4f} off {res[name][str(seed)]['offgrid']:.4f} "
                f"bias0 {res[name][str(seed)]['origin_bias_csv_tm_le_0.05']:+.4f} | +origin csv "
                f"{res[name+'+origin'][str(seed)]['csv']:.4f} off {res[name+'+origin'][str(seed)]['offgrid']:.4f} bias0 "
                f"{res[name+'+origin'][str(seed)]['origin_bias_csv_tm_le_0.05']:+.4f} ({time.perf_counter() - t0:.0f} s)")
        for v, per in res.items():
            keys = per[str(seeds[0])].keys()
            doc["cv"]["models"][v] = {
                "per_seed": per,
                "mean": {k: float(np.mean([per[str(s)][k] for s in seeds])) for k in keys},
                "sd": {k: (float(np.std([per[str(s)][k] for s in seeds], ddof=1)) if len(seeds) > 1 else None)
                       for k in keys},
                "seconds": time.perf_counter() - t0}
        save(doc, store)


# ------------------------------------------------------------------ task 2: LAO
def run_lao(device, doc, store, seed=1):
    import torch

    frame, source, ratios, rmap, X, R, y = setup()
    ha = X[:, 0]
    csv = source == "csv"
    fit = fitters()
    out = {"settings": {"seed": seed, "levels": LAO_LEVELS, "boundary_levels": [0.0, 30.0],
                        "exclude_offgrid_within_deg": 2.5, "metric_cond_equal": "sqrt(mean_c MSE_c) (report eq. 5)"},
           "levels": {}}
    for lev in LAO_LEVELS:
        te = csv & np.isclose(ha, lev)
        tr = ~te & ~((~csv) & (np.abs(ha - lev) < 2.5))
        ftr = frame[tr].reset_index(drop=True)
        conds_te, inv = cond_ids(X[te])
        entry = {"n_train_rows": int(tr.sum()), "n_test_rows": int(te.sum()), "n_test_conditions": len(conds_te),
                 "n_offgrid_excluded": int(((~csv) & (np.abs(ha - lev) < 2.5)).sum()), "models": {}}
        t0 = time.perf_counter()
        for name in BASE_MODELS:
            kw = {"source": source[tr]} if name.startswith("MLP") else {}
            p, inf = fit[name](ftr, ratios, seed, device, **kw)
            raw, org, conds, cur, mc = predict_both(p, X[te], R[te])
            for v, pred in ((name, raw), (f"{name}+origin", org)):
                pred = np.clip(pred, *S.OD_RANGE)
                ce, mse = cond_equal(y[te], pred, inv)
                entry["models"][v] = {"rmse_cond_equal": ce, "rmse": rmse(pred - y[te]),
                                      "mean_signed": float(np.mean(pred - y[te])),
                                      "per_condition_mse": [float(x) for x in mse]}
            if lev in (15.0, 30.0):
                for c, f in zip(conds, cur):
                    store[f"lao|{lev:g}|{name}|{c[0]:g}|{c[1]:g}|{c[2]:g}"] = f.astype(np.float32)
            if "_gp" in inf:
                inf.pop("_gp").release()
            torch.cuda.empty_cache()
        entry["conditions"] = conds_te.tolist()
        entry["seconds"] = time.perf_counter() - t0
        out["levels"][f"{lev:g}"] = entry
        log(f"LAO {lev:g}: " + " ".join(f"{v} {d['rmse_cond_equal']:.3f}/{d['mean_signed']:+.3f}"
                                         for v, d in entry["models"].items()) + f" ({entry['seconds']:.0f} s)")
        doc["lao"] = out
        save(doc, store)
    names = list(out["levels"]["0"]["models"])
    inner = [f"{lv:g}" for lv in LAO_LEVELS if lv not in (0.0, 30.0)]
    out["mean"] = {v: {"all_levels": {k: float(np.mean([out["levels"][f'{lv:g}']["models"][v][k] for lv in LAO_LEVELS]))
                                      for k in ("rmse_cond_equal", "rmse", "mean_signed")},
                       "interior_levels": {k: float(np.mean([out["levels"][lv]["models"][v][k] for lv in inner]))
                                           for k in ("rmse_cond_equal", "rmse", "mean_signed")}} for v in names}
    doc["lao"] = out
    save(doc, store)


# ------------------------------------------------------------------ task 3: plots
def shipped_curve(cond, rmap):
    from sprayod import a1
    from sprayod.domain import Condition
    from sprayod.engine import Corrector

    k = tuple(np.round(cond, 6))
    a1._R_CACHE[tuple(round(float(v), 9) for v in cond)] = rmap[k]  # training R (same as acquire._ratios)
    res = Corrector().correct(GRID.astype(np.float32), Condition(float(cond[0]), float(cond[1]), float(cond[2])))
    return np.asarray(res.tau_true, float)


def run_plots(doc, store):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from training.plot_style import PLOT_DPI, add_legend, apply_plot_rcparams, style_axis, styled_figure

    frame, source, ratios, rmap, X, R, y = setup()
    apply_plot_rcparams(plt)
    FIG.mkdir(parents=True, exist_ok=True)
    styles = {"Shipped (post-AL ET table)": ("k", ":"), "ET_direct": ("tab:blue", "--"),
              "MLP_a+origin": ("tab:red", "-"), "GP_all": ("tab:green", "-.")}
    picks, files = [], []

    def curve_for(prefix, name, c):
        return store[f"{prefix}|{name}|{c[0]:g}|{c[1]:g}|{c[2]:g}"].astype(float)

    def draw(path, c, prefix, with_shipped):
        k = np.all(np.isclose(X[:, :3], c, atol=1e-6), axis=1)
        mmax = float(X[k, 3].max())
        g = GRID <= max(mmax * 1.1, 0.5)
        fig, ax = styled_figure(plt)
        ax.plot(X[k, 3], y[k], "o", color="0.3", markersize=8, label="Simulation truth", zorder=5)
        lines = {"ET_direct": np.clip(curve_for(prefix, "ET_direct", c), 0, 8),
                 "MLP_a+origin": np.clip(origin_curve(curve_for(prefix, "MLP_a", c))[0], 0, 8),
                 "GP_all": np.clip(curve_for(prefix, "GP_all", c), 0, 8)}
        if with_shipped:
            try:
                lines = {"Shipped (post-AL ET table)": shipped_curve(c, rmap), **lines}
            except Exception as exc:  # domain errors
                log(f"shipped failed for {c}: {exc}")
        for lab, v in lines.items():
            col, ls = styles[lab]
            ax.plot(GRID[g], v[g], ls, color=col, linewidth=2.5, label=lab)
        style_axis(ax, "Measured OD, -", "True OD, -")
        ax.set_xlim(0, GRID[g][-1])
        ax.set_ylim(bottom=0)
        add_legend(ax, location="upper left")
        fig.savefig(path, dpi=PLOT_DPI)
        plt.close(fig)
        files.append(str(path.relative_to(ROOT)))

    # LAO: median and top-10 % conditions by MLP_a+origin per-condition MSE
    for lev in ("30", "15"):
        L = doc["lao"]["levels"][lev]
        mse = np.array(L["models"]["MLP_a+origin"]["per_condition_mse"])
        order = np.argsort(mse)
        for tag, q in (("median", 0.5), ("top10", 0.9)):
            i = int(order[int(round(q * (len(order) - 1)))])
            c = np.array(L["conditions"][i])
            path = FIG / f"spike_d_lao{lev}_{tag}.png"
            draw(path, c, f"lao|{lev}", with_shipped=False)
            picks.append({"file": path.name, "case": f"LAO held-out {lev} deg, {tag} (q={q})", "condition": c.tolist(),
                          "rmse_by_model": {v: float(np.sqrt(d["per_condition_mse"][i])) for v, d in L["models"].items()}})
    # AL: out-of-fold (seed 1) - median and top-10 % by MLP_a+origin condition RMSE
    al = source == "AL"
    conds, inv = cond_ids(X[al])
    po = store["cvrows|MLP_a+origin"].astype(float)[al]
    _, mse = cond_equal(y[al], po, inv)
    order = np.argsort(mse)
    for tag, q in (("median", 0.5), ("top10", 0.9)):
        i = int(order[int(round(q * (len(order) - 1)))])
        c = conds[i]
        path = FIG / f"spike_d_al_{tag}.png"
        draw(path, c, "cv", with_shipped=True)
        sel = np.all(np.isclose(X[:, :3], c, atol=1e-6), axis=1)
        picks.append({"file": path.name, "case": f"AL off-grid OOF seed 1, {tag} (q={q})", "condition": c.tolist(),
                      "rmse_by_model": {v: rmse(store[f"cvrows|{v}"].astype(float)[sel] - y[sel])
                                        for v in ("ET_direct", "MLP_a+origin", "GP_all", "MLP_a")}})
    doc["plots"] = {"files": files, "picks": picks,
                    "note": "LAO plots have no shipped line (shipped table was trained on the held-out level); "
                            "ET_direct there is trained without the level. AL plots: shipped table saw these rows."}
    save(doc, store)
    log("\n".join(files))


def shipped_bias(doc):
    """Reference: shipped table on all CSV rows at tau_meas <= 0.05 (in-sample, it was trained on them)."""
    from sprayod import a1
    from sprayod.domain import Condition
    from sprayod.engine import Corrector

    frame, source, ratios, rmap, X, R, y = setup()
    corr = Corrector()
    k = (source == "csv") & (X[:, 3] <= 0.05)
    pred = np.full(len(X), np.nan)
    for c in np.unique(np.round(X[k, :3], 6), axis=0):
        a1._R_CACHE[tuple(round(float(v), 9) for v in c)] = rmap[tuple(c)]
        sel = k & np.all(np.isclose(X[:, :3], c, atol=1e-6), axis=1)
        try:
            pred[sel] = corr.correct(X[sel, 3].astype(np.float32), Condition(*map(float, c))).tau_true
        except Exception as exc:
            log(f"shipped failed {c}: {exc}")
    e = pred[k] - y[k]
    doc["shipped_in_sample"] = {"origin_bias_csv_tm_le_0.05": float(np.nanmean(e)),
                                "origin_rmse_csv_tm_le_0.05": float(np.sqrt(np.nanmean(e ** 2))),
                                "n": int(np.isfinite(e).sum())}
    log(f"shipped in-sample bias0 {doc['shipped_in_sample']}")


def save(doc, store):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(CURVES, **store)


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "lao", "plots", "shipped"], required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    store = dict(np.load(CURVES)) if CURVES.exists() else {}
    doc.setdefault("device", device)
    if a.part == "cv":
        run_cv(a.seeds, device, doc, store)
    elif a.part == "lao":
        run_lao(device, doc, store)
    elif a.part == "shipped":
        shipped_bias(doc)
        save(doc, store)
    else:
        run_plots(doc, store)


if __name__ == "__main__":
    main()
