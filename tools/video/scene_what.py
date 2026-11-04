"""Scene 3 (30-40 s): what sprayod does — one real G2 frame, measured -> corrected.

The arrays come from sprayod.pipeline.compute with the settings of
examples/g2_plvf/README.md. Frame index 1 = source cell 53. The numbers on
screen are computed here and checked against examples/g2_plvf/expected_summary.json.
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

from common import ACCENT, MUTED, PANEL, ROOT, TEXT, background, clamp, ease, fade, lerp, paste_text, prog

DURATION = 10.0
FRAME = 1  # cell 53
EX = ROOT / "examples" / "g2_plvf"
IMG = 760
X0, Y0 = 170, 110  # image top-left
WIPE_T0, WIPE_D = 3.0, 2.2
FLAG_T0 = 6.0


def compute_frame() -> dict:
    from sprayod.pipeline import RunParams, compute

    p = RunParams(input_type="plvf", input=EX / "iso_octane_G2_PLVF_4frames.npz", key="plvf", plvf_unit="mm",
                  q_ext="auto", half_angle=10, diameter=7, focal=135, fnumber=2.8, distance=1230)
    out = compute(p)
    meas = np.asarray(out.tau_meas[FRAME], float)
    corr = np.asarray(out.result.tau_true[FRAME], float)
    flags = np.asarray(out.result.flags[FRAME]) != 0
    spray = meas > 0.05
    stats = {
        "mean_meas": float(meas[spray].mean()),
        "mean_corr": float(np.nanmean(corr[spray])),
        "flag_spray": float(flags[spray].mean()),
        "theta_c": float(out.camera.theta_c_deg),
    }
    exp = json.loads((EX / "expected_summary.json").read_text(encoding="utf-8"))["frames"][FRAME]
    assert exp["source_cell"] == 53
    assert abs(stats["mean_meas"] - exp["mean_tau_measured"]) < 1e-3, stats
    assert abs(stats["mean_corr"] - exp["mean_tau_corrected"]) < 1e-3, stats
    assert abs(stats["flag_spray"] - exp["flagged_spray_pixel_fraction"]) < 1e-3, stats
    return {"meas": meas, "corr": corr, "flags": flags, "stats": stats}


def to_rgb(a: np.ndarray) -> Image.Image:
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("magenta")
    rgba = cmap(np.ma.masked_invalid(np.clip(a, 0, 8) / 8.0))
    return Image.fromarray((rgba[..., :3] * 255).astype(np.uint8), "RGB").resize((IMG, IMG), Image.LANCZOS)


class Scene:
    def __init__(self, ctx=None):
        d = compute_frame()
        self.stats = d["stats"]
        self.meas, self.corr = to_rgb(d["meas"]), to_rgb(d["corr"])
        m = Image.fromarray((d["flags"] * 255).astype(np.uint8), "L").resize((IMG, IMG), Image.NEAREST)
        hatch = np.zeros((IMG, IMG), np.uint8)
        yy, xx = np.mgrid[:IMG, :IMG]
        hatch[((xx + yy) // 5) % 2 == 0] = 255
        self.flag_mask = Image.fromarray(np.minimum(np.asarray(m), hatch), "L")
        cb = matplotlib.colormaps["viridis"](np.linspace(1, 0, IMG))[:, :3]
        self.cbar = Image.fromarray((np.repeat(cb[:, None, :], 34, axis=1) * 255).astype(np.uint8), "RGB")

    def frame(self, t: float) -> Image.Image:
        img = background()
        u_in = prog(t, 0.0, 0.8)
        # image: wipe from measured to corrected
        w = ease((t - WIPE_T0) / WIPE_D)
        view = self.meas.copy()
        xw = int(IMG * w)
        if xw > 0:
            view.paste(self.corr.crop((0, 0, xw, IMG)), (0, 0))
        uf = prog(t, FLAG_T0, 0.7)
        if uf > 0:  # flagged pixels: light-grey hatch
            grey = Image.new("RGB", (IMG, IMG), (225, 225, 225))
            view.paste(grey, (0, 0), self.flag_mask.point(lambda v: int(v * 0.85 * uf)))
        frame_img = Image.new("RGB", (IMG + 8, IMG + 8), (60, 75, 95))
        frame_img.paste(view, (4, 4))
        if u_in < 1:
            frame_img = Image.blend(Image.new("RGB", frame_img.size, img.getpixel((X0, Y0))), frame_img, u_in)
        img.paste(frame_img, (X0 - 4, Y0 - 4))
        dr = ImageDraw.Draw(img)
        if 0 < w < 1:
            x = X0 + xw
            dr.line([(x, Y0 - 14), (x, Y0 + IMG + 14)], fill=ACCENT, width=5)
            dr.ellipse((x - 14, Y0 + IMG / 2 - 14, x + 14, Y0 + IMG / 2 + 14), fill=ACCENT)
        # label above the image (crossfade)
        paste_text(img, "Measured τ", (X0, Y0 - 62), 40, "semibold", TEXT, u_in * (1 - clamp((w - 0.3) / 0.4)))
        paste_text(img, "Corrected τ (sprayod)", (X0, Y0 - 62), 40, "semibold", ACCENT, clamp((w - 0.3) / 0.4))
        # colour bar 0-8, shared
        cx = X0 + IMG + 40
        img.paste(self.cbar, (cx, Y0))
        for v in range(0, 9, 2):
            y = Y0 + IMG - IMG * v / 8
            dr.line([(cx + 34, y), (cx + 44, y)], fill=TEXT, width=2)
            paste_text(img, str(v), (cx + 52, y), 26, "regular", TEXT, u_in, "lm")
        paste_text(img, "τ", (cx + 6, Y0 - 50), 32, "semibold", TEXT, u_in)

        # info panel
        px, py = 1210, 130
        up = prog(t, 0.5, 0.8)
        panel = Image.new("RGBA", (600, 660), (0, 0, 0, 0))
        ImageDraw.Draw(panel).rounded_rectangle((0, 0, 599, 659), 22, fill=PANEL + (int(230 * up),))
        img.paste(panel, (px, py), panel)
        paste_text(img, "Real frame: ECN Spray G2, iso-octane", (px + 34, py + 30), 28, "semibold", TEXT, up)
        paste_text(img, "examples\\g2_plvf, cell 53 (frame 2 of 4)", (px + 34, py + 70), 24, "regular", MUTED, up)
        paste_text(img, f"half-angle 10°, droplet 7 µm, θc {self.stats['theta_c']:.3f}°", (px + 34, py + 104), 24,
                   "regular", MUTED, up)
        paste_text(img, "Mean τ in the spray (measured τ > 0.05)", (px + 34, py + 175), 26, "regular", TEXT, up)
        s = self.stats
        paste_text(img, "measured", (px + 34, py + 225), 26, "regular", MUTED, up)
        paste_text(img, f"{s['mean_meas']:.2f}", (px + 34, py + 258), 72, "bold", TEXT, up)
        uc = prog(t, WIPE_T0 + 0.6, 1.2)
        paste_text(img, "→", (px + 230, py + 270), 60, "regular", MUTED, uc)
        paste_text(img, "corrected", (px + 330, py + 225), 26, "regular", MUTED, uc)
        val = lerp(s["mean_meas"], s["mean_corr"], uc)
        paste_text(img, f"{val:.2f}", (px + 330, py + 258), 72, "bold", ACCENT, uc)
        # flagged legend
        if uf > 0:
            ly = py + 420
            yy, xx = np.mgrid[:40, :40]
            hatch = Image.fromarray(np.where(((xx + yy) // 5) % 2 == 0, 217, 0).astype(np.uint8), "L")
            sw = Image.new("RGB", (40, 40), (253, 231, 37))  # viridis at the top of the scale
            sw.paste(Image.new("RGB", (40, 40), (225, 225, 225)), (0, 0), hatch)
            img.paste(Image.blend(Image.new("RGB", (40, 40), PANEL), sw, uf), (px + 34, ly + 4))
            paste_text(img, f"Flagged: {s['flag_spray']:.1%} of spray pixels", (px + 92, ly), 28, "semibold", TEXT, uf)
            paste_text(img, "measured τ above the trained range;", (px + 92, ly + 44), 24, "regular", MUTED, uf)
            paste_text(img, "the corrected value there is not physical", (px + 92, ly + 76), 24, "regular", MUTED, uf)
        return fade(img, t, DURATION, 0.4, 0.4)
