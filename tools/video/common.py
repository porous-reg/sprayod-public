"""Shared look for the sprayod how-to video: size, palette, fonts, easing, text."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
ROOT = Path(__file__).resolve().parents[2]  # repository root

BG = (14, 22, 33)          # deep navy
PANEL = (24, 35, 50)
TEXT = (232, 238, 245)
MUTED = (143, 163, 184)
ACCENT = (255, 181, 71)    # the one accent colour (amber)
RAY = (150, 200, 255)      # ballistic light

FONT_DIR = Path("C:/Windows/Fonts")
FONT_FILES = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf",
              "light": "segoeuil.ttf"}


@lru_cache(maxsize=64)
def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    path = FONT_DIR / FONT_FILES[weight]
    if not path.exists():
        path = FONT_DIR / "arial.ttf"
    return ImageFont.truetype(str(path), size)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease(x: float) -> float:
    """Cubic ease-in-out on [0, 1]."""
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x: float) -> float:
    x = clamp(x)
    return 1 - (1 - x) ** 3


def prog(t: float, t0: float, dur: float) -> float:
    """Eased progress of an animation that starts at t0 and lasts dur seconds."""
    return ease((t - t0) / dur) if dur > 0 else float(t >= t0)


def lerp(a, b, u):
    if isinstance(a, tuple):
        return tuple(lerp(x, y, u) for x, y in zip(a, b))
    return a + (b - a) * u


def background() -> Image.Image:
    return _background().copy()


@lru_cache(maxsize=1)
def _background() -> Image.Image:
    """Dark background with a soft vignette-like radial lift."""
    img = Image.new("RGB", (W, H), BG)
    glow = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(glow)
    d.ellipse((W * 0.15, -H * 0.3, W * 0.85, H * 0.9), fill=38)
    glow = glow.filter(ImageFilter.GaussianBlur(220))
    lift = Image.new("RGB", (W, H), (40, 62, 90))
    return Image.composite(lift, img, glow)


@lru_cache(maxsize=512)
def text_image(text: str, size: int, weight: str = "regular", color=TEXT) -> Image.Image:
    """RGBA image of one text line (tight box with a small margin)."""
    f = font(size, weight)
    l, t, r, b = f.getbbox(text)
    pad = 4
    img = Image.new("RGBA", (r - l + 2 * pad, int(size * 1.35) + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - l, pad), text, font=f, fill=color + (255,))
    return img


def paste_text(canvas: Image.Image, text: str, xy, size: int, weight: str = "regular",
               color=TEXT, alpha: float = 1.0, anchor: str = "lt") -> tuple[int, int]:
    """Draw text with opacity; anchor l/c/r + t/m. Returns the text size."""
    if alpha <= 0:
        im = text_image(text, size, weight, color)
        return im.size
    im = text_image(text, size, weight, color)
    if alpha < 1:
        im = im.copy()
        im.putalpha(im.getchannel("A").point(lambda a: int(a * alpha)))
    x, y = xy
    if anchor[0] == "c":
        x -= im.width / 2
    elif anchor[0] == "r":
        x -= im.width
    if anchor[1] == "m":
        y -= im.height / 2
    canvas.alpha_composite(im, (int(round(x)), int(round(y)))) if canvas.mode == "RGBA" else \
        canvas.paste(im, (int(round(x)), int(round(y))), im)
    return im.size


def fade(img: Image.Image, t: float, dur: float, fin: float = 0.4, fout: float = 0.4) -> Image.Image:
    """Dip to the background colour at the start and the end of a scene."""
    a = min(clamp(t / fin) if fin else 1.0, clamp((dur - t) / fout) if fout else 1.0)
    a = ease(a)
    if a >= 1:
        return img
    return Image.blend(Image.new("RGB", img.size, BG), img.convert("RGB"), a)


def rounded_panel(size, radius=24, fill=PANEL + (235,), outline=None) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=fill,
                                          outline=outline, width=2 if outline else 0)
    return img


def shadow(size, radius=24, blur=30, opacity=150) -> Image.Image:
    pad = blur * 2
    m = Image.new("L", (size[0] + 2 * pad, size[1] + 2 * pad), 0)
    ImageDraw.Draw(m).rounded_rectangle((pad, pad, pad + size[0], pad + size[1]), radius, fill=opacity)
    m = m.filter(ImageFilter.GaussianBlur(blur))
    img = Image.new("RGBA", m.size, (0, 0, 0, 0))
    img.putalpha(m)
    return img


def draw_cursor(canvas: Image.Image, x: float, y: float, scale: float = 1.0) -> None:
    """Arrow mouse pointer with the tip at (x, y)."""
    pts = [(0, 0), (0, 34), (8, 26), (14, 40), (20, 37), (14, 24), (25, 24)]
    s = 1.15 * scale
    poly = [(x + px * s, y + py * s) for px, py in pts]
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(px + 3, py + 4) for px, py in poly], fill=(0, 0, 0, 110))
    box = (int(x) - 20, int(y) - 20, int(x) + 80, int(y) + 90)
    region = sh.crop(box).filter(ImageFilter.GaussianBlur(3))
    canvas.paste(region, box[:2], region)
    d = ImageDraw.Draw(canvas)
    d.polygon(poly, fill=(255, 255, 255), outline=(20, 20, 20))
    d.line(poly + [poly[0]], fill=(20, 20, 20), width=2)


def draw_ripple(canvas: Image.Image, x: float, y: float, u: float) -> None:
    """Click ripple, u in [0, 1] from the click."""
    if not 0 <= u <= 1:
        return
    r = 10 + 46 * ease_out(u)
    a = int(220 * (1 - u))
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse((x - r, y - r, x + r, y + r), outline=ACCENT + (a,), width=5)
    if u < 0.5:
        r2 = 12 * (1 - u)
        d.ellipse((x - r2, y - r2, x + r2, y + r2), fill=ACCENT + (int(160 * (1 - 2 * u)),))
    canvas.paste(layer, (0, 0), layer)


def draw_subtitle(canvas: Image.Image, lines: list[str], position: str = "bottom", alpha: float = 1.0) -> None:
    """White text on a semi-transparent dark bar, centred, ~36 px."""
    if not lines or alpha <= 0:
        return
    f = font(36, "semibold")
    widths = [f.getlength(s) for s in lines]
    lh = 50
    bw, bh = int(max(widths)) + 64, lh * len(lines) + 26
    x0 = (W - bw) // 2
    y0 = H - bh - 34 if position == "bottom" else 34
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), 14, fill=(0, 0, 0, int(215 * alpha)))
    for i, s in enumerate(lines):
        d.text((W / 2, y0 + 13 + i * lh + lh / 2), s, font=f, fill=(255, 255, 255, int(255 * alpha)),
               anchor="mm")
    canvas.paste(layer, (0, 0), layer)
