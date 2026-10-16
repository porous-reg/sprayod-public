"""Scene 2 (8-30 s): why — schematic of the measurement, then the real simulation curves.

The curves are the real rows of actual_multi_scattering_5col.csv at f/5.0 and
droplet 8.549 um for half-angles 0, 10, 20, 30 deg. The callout value is read
from the same rows (true OD 8, half-angle 30).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from common import (ACCENT, BG, H, MUTED, RAY, TEXT, W, background, clamp, ease, fade,  # noqa: E402
                    lerp, paste_text, prog)

DURATION = 22.0
CSV = Path(r"B:\FTP\DJSHS\outputs\multi_scattering_actual_20260913\actual_multi_scattering_5col.csv")
F_STOP, DIAM = 5.0, 8.549
ANGLES = (0, 10, 20, 30)
PLOT_T0 = 12.2  # the plot part starts here (scene time)
CARD_X = 1360  # left edge of the callout card (px)


def load_curves(path: Path = CSV) -> dict[int, np.ndarray]:
    rows: dict[int, list] = {a: [] for a in ANGLES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            a = int(float(r["diffuser_half_angle_deg"]))
            if a in rows and float(r["f_stop"]) == F_STOP and abs(float(r["droplet_diameter_um"]) - DIAM) < 1e-6:
                rows[a].append((float(r["true_od"]), float(r["measured_od"])))
    out = {a: np.array(sorted(v)) for a, v in rows.items()}
    for a, v in out.items():
        if len(v) == 0:
            raise ValueError(f"no rows for half-angle {a} at f/{F_STOP}, d {DIAM}")
    return out


def callout_value(curves) -> float:
    v = curves[30]
    hit = v[np.isclose(v[:, 0], 8.0)]
    if len(hit) != 1:
        raise ValueError("no unique row for true OD 8 at 30 deg")
    return float(hit[0, 1])


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(x)) for x in c)


# ---------------------------------------------------------------- schematic
AXIS_Y = 470
CONE_Y = 300
DIFF_X = 250
SPRAY_C = (800, AXIS_Y)
LENS_X = 1330
LENS_HALF = 125
SENSOR_X = 1640


def _image_y(y):  # spray plane (x=800) imaged on the sensor, inverted
    m = (SENSOR_X - LENS_X) / (LENS_X - SPRAY_C[0])
    return AXIS_Y - (y - AXIS_Y) * m


def _polyline_partial(pts, u):
    """The first fraction u (by length) of a polyline."""
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(seg)
    left = total * clamp(u)
    out = [pts[0]]
    for (a, b), L in zip(zip(pts, pts[1:]), seg):
        if left >= L:
            out.append(b)
            left -= L
        else:
            f = left / L if L else 0
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            break
    return out


class Scene:
    def __init__(self, ctx=None):
        self.curves = load_curves()
        self.callout = callout_value(self.curves)
        rng = np.random.default_rng(3)
        n = 70
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = np.sqrt(rng.uniform(0, 1, n))
        self.drops = [(SPRAY_C[0] + 150 * r * math.cos(a), SPRAY_C[1] + 165 * r * math.sin(a), rng.uniform(5, 11))
                      for a, r in zip(ang, rad)]
        # ballistic rays: straight to the lens, then to the image point
        self.ballistic = [[(DIFF_X + 12, y), (LENS_X, y), (SENSOR_X, _image_y(y))] for y in (395, 440, 500, 545)]
        # scattered rays from droplets: in from the diffuser, out at an angle
        self.scat_hit, self.scat_miss = [], []
        for (sx, sy), ly in (((760, 520), 420), ((840, 410), 560), ((800, 470), 380)):
            # hits the lens aperture at ly, then goes to the image point of that droplet
            self.scat_hit.append([(DIFF_X + 12, sy), (sx, sy), (LENS_X, ly), (SENSOR_X, _image_y(sy))])
        for (sx, sy), ang_deg, L in (((730, 430), -32, 330), ((870, 500), 30, 330), ((790, 370), -55, 230),
                                     ((820, 560), 48, 200), ((760, 480), 160, 200), ((850, 440), -22, 360)):
            a = math.radians(ang_deg)
            end = (sx + L * math.cos(a), sy + L * math.sin(a))
            self.scat_miss.append([(DIFF_X + 12, sy), (sx, sy), end])
        self._fig = None

    # ---- schematic drawing
    def _schematic(self, img: Image.Image, t: float) -> None:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d, g = ImageDraw.Draw(layer), ImageDraw.Draw(glow)

        def a255(u):
            return int(255 * clamp(u))

        # diffuser + cone
        u = prog(t, 0.2, 0.8)
        g.rounded_rectangle((DIFF_X - 18, 250, DIFF_X + 30, 690), 14, fill=(200, 225, 255, int(150 * u)))
        d.rounded_rectangle((DIFF_X - 6, 255, DIFF_X + 12, 685), 8, fill=(235, 245, 255, a255(u)))
        uc = prog(t, 0.9, 0.8)
        th = math.radians(24)
        cx0, cy0 = DIFF_X + 12, CONE_Y  # light leaves each diffuser point in a cone
        d.line([(cx0, cy0), (cx0 + 300, cy0)], fill=MUTED + (int(160 * uc),), width=2)
        for sgn in (-1, 1):
            d.line([(cx0, cy0), (cx0 + 300 * math.cos(th), cy0 + sgn * 300 * math.sin(th))],
                   fill=MUTED + (int(220 * uc),), width=3)
        d.arc((cx0 - 170, cy0 - 170, cx0 + 170, cy0 + 170), -24, 0, fill=ACCENT + (a255(uc),), width=4)
        # spray droplets
        us = prog(t, 0.6, 1.0)
        for x, y, r in self.drops:
            d.ellipse((x - r, y - r, x + r, y + r), fill=(170, 190, 215, int(210 * us)))
        # lens + camera
        ul = prog(t, 1.0, 0.8)
        d.ellipse((LENS_X - 22, AXIS_Y - LENS_HALF - 8, LENS_X + 22, AXIS_Y + LENS_HALF + 8),
                  fill=(120, 170, 220, int(120 * ul)), outline=(190, 220, 255, a255(ul)), width=3)
        for sgn in (-1, 1):  # aperture stops
            y0 = AXIS_Y + sgn * (LENS_HALF + 10)
            d.line([(LENS_X, y0), (LENS_X, y0 + sgn * 70)], fill=TEXT + (a255(ul),), width=6)
        d.rounded_rectangle((SENSOR_X - 6, 330, SENSOR_X + 190, 610), 18, fill=(40, 55, 75, a255(ul)),
                            outline=(110, 130, 155, a255(ul)), width=3)
        d.rectangle((SENSOR_X - 6, 380, SENSOR_X + 6, 560), fill=(90, 110, 140, a255(ul)))
        img.paste(glow.filter(ImageFilter.GaussianBlur(18)), (0, 0), glow.filter(ImageFilter.GaussianBlur(18)))
        img.paste(layer, (0, 0), layer)
        # labels
        lu = prog(t, 1.4, 0.8)
        for text, x in (("Diffuse backlight", DIFF_X), ("Spray", SPRAY_C[0]), ("Lens", LENS_X),
                        ("Camera", SENSOR_X + 92)):
            paste_text(img, text, (x, 720), 32, "semibold", TEXT, lu, "ct")
        paste_text(img, "half-angle θ", (DIFF_X + 200, CONE_Y - 92), 28, "regular", ACCENT, prog(t, 1.4, 0.8), "lt")

        # rays
        rays = Image.new("RGBA", img.size, (0, 0, 0, 0))
        rglow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        rd, rg = ImageDraw.Draw(rays), ImageDraw.Draw(rglow)
        for i, path in enumerate(self.ballistic):
            p = _polyline_partial(path, ease((t - 3.5 - 0.15 * i) / 1.8))
            if len(p) > 1:
                rd.line(p, fill=RAY + (200,), width=3, joint="curve")
        for i, path in enumerate(self.scat_miss):
            p = _polyline_partial(path, ease((t - 6.3 - 0.12 * i) / 1.6))
            if len(p) > 1:
                rd.line(p, fill=MUTED + (140,), width=3, joint="curve")
        for i, path in enumerate(self.scat_hit):
            p = _polyline_partial(path, ease((t - 6.8 - 0.2 * i) / 1.9))
            if len(p) > 1:
                rd.line(p, fill=ACCENT + (255,), width=4, joint="curve")
                rg.line(p, fill=ACCENT + (170,), width=14, joint="curve")
        rglow = rglow.filter(ImageFilter.GaussianBlur(8))
        img.paste(rglow, (0, 0), rglow)
        img.paste(rays, (0, 0), rays)
        # legend
        ul2 = prog(t, 4.2, 0.8)
        y = 790
        for col, text, uu in ((RAY, "ballistic light", ul2), (MUTED, "scattered, misses the lens", prog(t, 6.6, 0.8)),
                              (ACCENT, "scattered, still enters the lens", prog(t, 7.4, 0.8))):
            if uu > 0:
                ImageDraw.Draw(img).line([(560, y + 20), (620, y + 20)], fill=tuple(int(lerp(b, c, uu)) for b, c in zip(BG, col)), width=5)
                paste_text(img, text, (640, y + 2), 28, "regular", TEXT, uu)
            y += 42
        # message
        um = prog(t, 8.6, 0.9)
        paste_text(img, "Scattered light that still reaches the camera", (W / 2, 120 - 15 * (1 - um)), 46, "semibold", TEXT, um, "cm")
        paste_text(img, "makes the spray look thinner.", (W / 2, 180 - 15 * (1 - um)), 46, "semibold", ACCENT, um, "cm")

    # ---- plot
    def _plot(self, tp: float) -> Image.Image:
        """Matplotlib plot with transparent background; tp = time since the plot start."""
        plt.rcParams.update({"font.family": "Segoe UI", "font.size": 22})
        if self._fig is None:
            self._fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
            self._fig.patch.set_alpha(0)
        fig = self._fig
        fig.clf()
        ax = fig.add_axes((0.12, 0.29, 0.50, 0.56))
        ax.set_facecolor((0, 0, 0, 0))
        fg, mu = _hex(TEXT), _hex(MUTED)
        for s in ax.spines.values():
            s.set_color(mu)
            s.set_linewidth(1.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=fg, labelsize=22, width=1.5, length=6)
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, 8.0)
        ax.set_xticks(range(0, 9, 2))
        ax.set_yticks(range(0, 9, 2))
        ax.grid(True, color=(1, 1, 1, 0.08), lw=1)
        ax.set_xlabel("True OD", color=fg, fontsize=26, fontweight="semibold")
        ax.set_ylabel("Measured OD", color=fg, fontsize=26, fontweight="semibold")
        a0 = clamp(tp / 0.8)
        ax.plot([0, 8], [0, 8], "--", color=mu, lw=2.2, alpha=a0)
        if a0 > 0:
            ax.text(2.6, 3.0, "ideal (no scattering)", color=mu, fontsize=20, rotation=32, alpha=a0,
                    rotation_mode="anchor")
        for i, a in enumerate(ANGLES):
            u = ease((tp - 0.9 - 0.9 * i) / 1.6)
            if u <= 0:
                continue
            col = _hex(lerp((140, 170, 205), ACCENT, i / 3))
            v = self.curves[a]
            xm = 8.0 * u
            keep = v[:, 0] <= xm
            xs, ys = list(v[keep, 0]), list(v[keep, 1])
            if xm < 8.0 and keep.sum() < len(v):
                xs.append(xm)
                ys.append(float(np.interp(xm, v[:, 0], v[:, 1])))
            ax.plot(xs, ys, "-", color=col, lw=4.5, solid_capstyle="round")
            ax.plot(v[keep, 0], v[keep, 1], "o", color=col, ms=6)
            if u >= 1:
                ax.text(8.15, v[-1, 1], f"{a}°", color=col, fontsize=24, fontweight="bold", va="center",
                        clip_on=False)
        fig.text(0.12, 0.935, "Measured OD vs true OD (simulation)", color=fg, fontsize=32, fontweight="bold")
        fig.text(0.12, 0.893, f"f/{F_STOP:.1f}, droplet {DIAM} µm, diffuser half-angle 0–30°   ·   "
                 "data: actual_multi_scattering_5col.csv", color=mu, fontsize=19)
        # callout
        uc = ease((tp - 5.6) / 0.8)
        if uc > 0:
            x, y = 8.0, self.callout
            ax.plot([x], [y], "o", ms=26 + 6 * math.sin(tp * 5), mfc="none", mec=_hex(ACCENT), mew=3.5,
                    alpha=uc, clip_on=False)
            ax.annotate("", xy=(8.95, y), xytext=(9.35, y), annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=_hex(ACCENT), lw=3, alpha=uc, mutation_scale=24))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        return Image.fromarray(buf.copy(), "RGBA")

    def _point_y(self) -> float:
        """Screen y of (true OD 8, 30 deg) for the axes box above."""
        bottom, height = H * (1 - 0.29), H * 0.56
        return bottom - self.callout / 8.0 * height

    def frame(self, t: float) -> Image.Image:
        img = background()
        if t < PLOT_T0 + 0.1:
            self._schematic(img, t)
            u = prog(t, PLOT_T0 - 0.8, 0.8)
            if u > 0:  # dip the schematic out
                img = Image.blend(img, background(), u)
        if t >= PLOT_T0:
            tp = t - PLOT_T0
            p = self._plot(tp)
            ua = clamp(tp / 0.6)
            if ua < 1:
                a = p.getchannel("A").point(lambda v: int(v * ua))
                p.putalpha(a)
            img.paste(p, (0, 0), p)
            uc = prog(tp, 5.6, 0.8)
            if uc > 0:  # callout card, right side
                x0, y0 = CARD_X, int(self._point_y()) - 125
                card = Image.new("RGBA", (500, 250), (0, 0, 0, 0))
                ImageDraw.Draw(card).rounded_rectangle((0, 0, 499, 249), 20, fill=(24, 35, 50, int(235 * uc)),
                                                       outline=ACCENT + (int(255 * uc),), width=3)
                img.paste(card, (x0, y0), card)
                paste_text(img, "Half-angle 30°", (x0 + 32, y0 + 26), 30, "regular", MUTED, uc)
                paste_text(img, "true OD 8", (x0 + 32, y0 + 72), 46, "semibold", TEXT, uc)
                paste_text(img, f"→ measured {self.callout:.2f}", (x0 + 32, y0 + 140), 54, "bold", ACCENT, uc)
        return fade(img, t, DURATION, 0.4, 0.4)
