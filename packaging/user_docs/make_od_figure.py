"""Figure for user guide section 1: measured vs true optical depth (simulation data).

Usage: python packaging/user_docs/make_od_figure.py [CSV]

CSV: the 5-column Multi-Scattering simulation table
(diffuser_half_angle_deg, f_stop, droplet_diameter_um, true_od, measured_od).
Default: B:/FTP/DJSHS/outputs/multi_scattering_actual_20260913/actual_multi_scattering_5col.csv
The figure uses f/5.0, d = 8.549 um and half-angles 0-30 deg (the validated range).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import PLOT_DPI, PLOT_LINEWIDTH, add_legend, apply_plot_rcparams, style_axis, styled_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CSV = Path("B:/FTP/DJSHS/outputs/multi_scattering_actual_20260913/actual_multi_scattering_5col.csv")
OUT = ROOT / "docs" / "user_guide" / "img" / "00_measured_vs_true.png"
F_STOP, DIAMETER = 5.0, 8.549


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    csv = Path(argv[0]) if argv else CSV
    a = np.genfromtxt(csv, delimiter=",", skip_header=1)
    sel = (a[:, 1] == F_STOP) & np.isclose(a[:, 2], DIAMETER) & (a[:, 0] <= 30)
    a = a[sel]
    apply_plot_rcparams(plt)
    fig, ax = styled_figure(plt)
    ax.plot([0, 8], [0, 8], "--", color="black", linewidth=1.5, label="no scattering bias")
    cmap = matplotlib.colormaps["viridis"]
    angles = sorted(set(a[:, 0]))
    for i, ha in enumerate(angles):
        s = a[a[:, 0] == ha]
        s = s[np.argsort(s[:, 3])]
        ax.plot(s[:, 3], s[:, 4], "-", color=cmap(i / (len(angles) - 1) * 0.9),
                linewidth=PLOT_LINEWIDTH, label=f"half-angle {ha:g}°")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    style_axis(ax, "True optical depth τ_true", "Measured optical depth τ_meas")
    add_legend(ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=PLOT_DPI)
    print("wrote", OUT, "from", int(sel.sum()), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
