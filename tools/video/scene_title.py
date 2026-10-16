"""Scene 1 (0-8 s): title card."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import ACCENT, H, MUTED, TEXT, W, background, fade, paste_text, prog

DURATION = 8.0


class Scene:
    def __init__(self, ctx=None):
        rng = np.random.default_rng(7)
        n = 70
        self.drops = np.c_[rng.uniform(0, W, n), rng.uniform(0, H, n), rng.uniform(2, 7, n),
                           rng.uniform(8, 30, n), rng.uniform(0.15, 0.45, n)]

    def _droplets(self, img: Image.Image, t: float, alpha: float) -> None:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for x, y, r, v, a in self.drops:
            yy = (y + v * t) % H
            d.ellipse((x - r, yy - r, x + r, yy + r), fill=(150, 200, 255, int(255 * a * alpha * 0.5)))
        layer = layer.filter(ImageFilter.GaussianBlur(1.2))
        img.paste(layer, (0, 0), layer)

    def frame(self, t: float) -> Image.Image:
        img = background()
        self._droplets(img, t, prog(t, 0.0, 1.5))
        cy = 400
        u = prog(t, 0.4, 1.0)
        paste_text(img, "sprayod", (W / 2, cy - 40 * (1 - u)), 150, "bold", TEXT, u, "cm")
        ub = prog(t, 1.1, 0.8)
        if ub > 0:
            half = 230 * ub
            ImageDraw.Draw(img).rounded_rectangle((W / 2 - half, cy + 92, W / 2 + half, cy + 100), 4, fill=ACCENT)
        u2 = prog(t, 1.6, 0.9)
        paste_text(img, "Multiple-scattering correction for spray extinction imaging",
                   (W / 2, cy + 175 + 20 * (1 - u2)), 52, "light", TEXT, u2, "cm")
        u3 = prog(t, 2.4, 0.9)
        paste_text(img, "KAIST CNP²", (W / 2, cy + 275), 40, "semibold", ACCENT, u3, "cm")
        u4 = prog(t, 3.0, 0.9)
        paste_text(img, "How to use  ·  student guide", (W / 2, cy + 335), 30, "regular", MUTED, u4, "cm")
        return fade(img, t, DURATION, 0.3, 0.5)
