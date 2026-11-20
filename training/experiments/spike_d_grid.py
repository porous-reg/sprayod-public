"""Fair visual check: random conditions (seed 20261120) + each model's worst condition, from stored spike D curves."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from training.experiments import spike_d as D
from training.plot_style import PLOT_DPI, apply_plot_rcparams, style_axis
store = dict(np.load(D.CURVES, allow_pickle=True))
frame, source, ratios, rmap, X, R, y = D.setup()
G = D.GRID
MODELS = {"ET": ("ET_direct", "tab:blue", "--"), "MLP": ("MLP_a", "tab:red", "-"), "GP": ("GP_all", "tab:green", "-.")}
def curve(prefix, name, c):
    v = store[f"{prefix}|{name}|{c[0]:g}|{c[1]:g}|{c[2]:g}"].astype(float)
    if name == "MLP_a": v = D.origin_curve(v)[0]
    return np.clip(v, 0, 8)
def conds(prefix):
    out = set()
    for k in store:
        p = k.split("|")
        if "|".join(p[:-3]) == prefix: out.add(tuple(float(x) for x in p[-3:]))
    return sorted(out)
def rows(c):
    k = np.all(np.isclose(X[:, :3], c, atol=1e-6), axis=1); return X[k, 3], y[k]
def cmse(prefix, name, c):
    m, t = rows(c); p = np.interp(m, G, curve(prefix, name, c)); return float(np.sqrt(np.mean((p - t) ** 2)))
sets = {"LAO30": ("lao|30", conds("lao|30|ET_direct")), "LAO15": ("lao|15", conds("lao|15|ET_direct")), "AL-CV": ("cv", conds("cv|ET_direct"))}
rng = np.random.default_rng(20261120)
picks = []
for lab, n in (("LAO30", 4), ("LAO15", 4), ("AL-CV", 4)):
    pre, cs = sets[lab]
    for i in rng.choice(len(cs), n, replace=False): picks.append((lab, pre, cs[i], "random"))
for lab in ("LAO30", "LAO15"):
    pre, cs = sets[lab]
    for mk, (name, _, _) in MODELS.items():
        worst = max(cs, key=lambda c: cmse(pre, name, c)); picks.append((lab, pre, worst, f"worst {mk}"))
def page(items, path):
    apply_plot_rcparams(plt)
    n = len(items); cols = 4; rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 7.1 / 2.54 * 1.6, rws * 6.0 / 2.54 * 1.6), constrained_layout=True)
    for ax, (lab, pre, c, why) in zip(axs.flat, items):
        m, t = rows(c); g = G <= max(m.max() * 1.1, 0.5)
        ax.plot(m, t, "o", color="0.3", markersize=5, zorder=5)
        txt = []
        for mk, (name, col, ls) in MODELS.items():
            ax.plot(G[g], curve(pre, name, c)[g], ls, color=col, linewidth=2)
            txt.append(f"{mk} {cmse(pre, name, c):.2f}")
        ax.text(0.03, 0.97, f"{lab} {why}\nHA {c[0]:g}, F{c[1]:g}, d {c[2]:g}\n" + " / ".join(txt), transform=ax.transAxes,
                va="top", fontsize=9)
        style_axis(ax, "Measured OD, -", "True OD, -"); ax.set_ylim(0, 8.3)
    for ax in list(axs.flat)[n:]: ax.axis("off")
    h = [plt.Line2D([], [], color=col, ls=ls, lw=2) for _, col, ls in MODELS.values()] + [plt.Line2D([], [], color="0.3", marker="o", ls="")]
    fig.legend(h, ["ET", "MLP (+origin)", "GP", "Simulation truth"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight"); plt.close(fig); print(path)
page(picks[:12], D.FIG / "spike_d_grid_random.png")
page(picks[12:], D.FIG / "spike_d_grid_worst.png")
