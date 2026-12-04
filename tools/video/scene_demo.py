"""Scene 4 (40-80 s): the real GUI, from the images and timeline of gui_capture.py.

The camera (zoom/pan) and the cursor are eased between the keyframes that the
capture recorded; the window images are shown unchanged.
"""
from __future__ import annotations

import bisect
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from common import ACCENT, H, PANEL, TEXT, W, background, draw_cursor, draw_ripple, ease, fade, paste_text
from subtitles import DEMO_STEPS

DURATION = 40.0
OUT_CX, OUT_CY = W / 2, 470  # where the camera centre lands on screen
CHIPS = {"open": "sprayod GUI", "type": "1  Input", "file": "1  Input", "key": "1  Input", "half": "2  Spray",
         "diam": "2  Spray", "camera": "3  Collection angle", "output": "4  Output", "run": "5  Run",
         "slider": "6  Results", "export": "7  Export"}


def _track(keys, t, log_last=False):
    """Eased piecewise interpolation of [t, v1, v2, ...] keyframes (hold outside)."""
    times = [k[0] for k in keys]
    i = bisect.bisect_right(times, t) - 1
    if i < 0:
        return keys[0][1:]
    if i >= len(keys) - 1:
        return keys[-1][1:]
    a, b = keys[i], keys[i + 1]
    u = ease((t - a[0]) / (b[0] - a[0])) if b[0] > a[0] else 1.0
    out = [x + (y - x) * u for x, y in zip(a[1:], b[1:])]
    if log_last:
        out[-1] = math.exp(math.log(a[-1]) + (math.log(b[-1]) - math.log(a[-1])) * u)
    return out


class Scene:
    def __init__(self, ctx):
        self.dir = Path(ctx["capture_dir"])
        self.tl = json.loads((self.dir / "timeline.json").read_text(encoding="utf-8"))
        self.img_times = [x[0] for x in self.tl["images"]]
        self.ww, self.wh = self.tl["size"]
        if abs(self.tl["duration"] - DURATION) > 1e-6:
            raise ValueError("capture duration differs from the scene duration")

    @lru_cache(maxsize=6)
    def _load(self, name):
        return Image.open(self.dir / name).convert("RGB")

    def _shot(self, t):
        i = max(0, bisect.bisect_right(self.img_times, t) - 1)
        return self._load(self.tl["images"][i][1])

    def frame(self, t: float) -> Image.Image:
        img = background()
        cx, cy, s = _track(self.tl["camera"], t, log_last=True)

        def to_out(x, y):
            return (x - cx) * s + OUT_CX, (y - cy) * s + OUT_CY

        shot = self._shot(t)
        # visible part of the window
        ox0, oy0 = to_out(0, 0)
        ox1, oy1 = to_out(self.ww, self.wh)
        vx0, vy0, vx1, vy1 = max(ox0, 0), max(oy0, 0), min(ox1, W), min(oy1, H)
        # border/shadow when the whole window is in view
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((ox0 - 3, oy0 - 3, ox1 + 3, oy1 + 3), 6, outline=(70, 90, 115), width=3)
        px0, py0 = round(vx0), round(vy0)
        px1, py1 = round(vx1), round(vy1)
        if px1 > px0 and py1 > py0:
            sx0 = (px0 - OUT_CX) / s + cx
            sy0 = (py0 - OUT_CY) / s + cy
            sx1 = (px1 - OUT_CX) / s + cx
            sy1 = (py1 - OUT_CY) / s + cy
            box = (max(0.0, sx0), max(0.0, sy0), min(float(self.ww), sx1), min(float(self.wh), sy1))
            part = shot.resize((px1 - px0, py1 - py0), Image.LANCZOS if s < 1 else Image.BICUBIC, box=box)
            img.paste(part, (px0, py0))

        # click ripples and cursor
        for tc, x, y in self.tl["clicks"]:
            if 0 <= t - tc <= 0.5:
                draw_ripple(img, *to_out(x, y), (t - tc) / 0.5)
        x, y = _track(self.tl["cursor"], t)
        draw_cursor(img, *to_out(x, y))

        # step chip (top left)
        step = next((n for n, a, b in DEMO_STEPS if a <= t < b), DEMO_STEPS[-1][0])
        label = CHIPS[step]
        f_w = 22 * len(label) + 70
        chip = Image.new("RGBA", (f_w, 56), (0, 0, 0, 0))
        ImageDraw.Draw(chip).rounded_rectangle((0, 0, f_w - 1, 55), 28, fill=PANEL + (235,))
        img.paste(chip, (36, 26), chip)
        ImageDraw.Draw(img).ellipse((58, 46, 74, 62), fill=ACCENT)
        paste_text(img, label, (88, 54), 30, "semibold", TEXT, 1.0, "lm")
        return fade(img, t, DURATION, 0.4, 0.4)
