"""Scenes 5 and 6: tips card (80-92 s) and end card (92-95 s)."""
from __future__ import annotations

from PIL import Image, ImageDraw

from common import ACCENT, BG, MUTED, PANEL, TEXT, W, background, fade, font, paste_text, prog

TIPS = [
    "Half-angle = half of the full diffuser angle (20° diffuser → 10)",
    "Choose PLVF unit / OD log base — no defaults on purpose",
    "Flagged pixels and the grey region are outside the trained range — not physical",
    "Use backlit (extinction) movies, not scattering images",
]


class Tips:
    DURATION = 12.0

    def __init__(self, ctx=None):
        pass

    def frame(self, t: float) -> Image.Image:
        img = background()
        u = prog(t, 0.2, 0.7)
        paste_text(img, "Tips", (180, 80 + 20 * (1 - u)), 72, "bold", TEXT, u)
        ImageDraw.Draw(img).rounded_rectangle((184, 182, 184 + 120 * u, 188), 3, fill=ACCENT)
        f = font(38, "regular")
        for i, tip in enumerate(TIPS):
            ui = prog(t, 0.9 + 0.75 * i, 0.8)
            if ui <= 0:
                continue
            y = 240 + i * 158
            x = 180 + 80 * (1 - ui)
            w = 1560
            panel = Image.new("RGBA", (w, 128), (0, 0, 0, 0))
            ImageDraw.Draw(panel).rounded_rectangle((0, 0, w - 1, 127), 22, fill=PANEL + (int(235 * ui),))
            img.paste(panel, (int(x), y), panel)
            d = ImageDraw.Draw(img)
            cx, cy = x + 64, y + 64
            col = tuple(int(b + (a - b) * ui) for a, b in zip(ACCENT, PANEL))
            d.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), fill=col)
            paste_text(img, str(i + 1), (cx, cy - 2), 34, "bold", BG, ui, "cm")
            assert f.getlength(tip) < w - 160, tip
            paste_text(img, tip, (x + 124, cy - 2), 38, "regular", TEXT, ui, "lm")
        return fade(img, t, self.DURATION, 0.4, 0.4)


class End:
    DURATION = 3.0

    def __init__(self, ctx=None):
        pass

    def frame(self, t: float) -> Image.Image:
        img = background()
        u = prog(t, 0.1, 0.6)
        paste_text(img, "sprayod", (W / 2, 250), 96, "bold", TEXT, u, "cm")
        paste_text(img, "Read more", (W / 2, 390), 34, "regular", MUTED, u, "cm")
        paste_text(img, "README_EN.txt   ·   sprayod_User_Guide.pdf   ·   examples\\g2_plvf",
                   (W / 2, 455), 44, "semibold", TEXT, u, "cm")
        u2 = prog(t, 0.4, 0.6)
        ImageDraw.Draw(img).rounded_rectangle((W / 2 - 60 * u2, 545, W / 2 + 60 * u2, 551), 3, fill=ACCENT)
        paste_text(img, "KAIST CNP²", (W / 2, 620), 48, "semibold", ACCENT, u2, "cm")
        return fade(img, t, self.DURATION, 0.4, 0.6)
