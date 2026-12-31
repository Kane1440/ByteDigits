"""Drawing helpers shared by the two language editions of the Ring46 animation."""

from functools import lru_cache
import glob
import math
from pathlib import Path

from PIL import ImageColor, ImageFont

EN = False
faces = {}
pen = None
PAPER = "#FAFAF3"
NAVY = "#11182C"
BLUE = "#2946F8"
GREY = "#505B72"
LINE = "#CAD0DC"
LIME = "#D2FB60"
ORANGE = "#E4491F"
S = 2
W, H = 960, 600


def mix(a, b, p):
    p = max(0, min(1, p))
    return tuple(
        round(x + (y - x) * p)
        for x, y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b))
    )


def ease(t):
    v = max(0, min(1, t))
    return v * v * (3 - 2 * v)


def pos(*v):
    return tuple(round(d * S) for d in v)


def box(x, y, w, h, fill, r=0, stroke=None, th=1):
    pen.rounded_rectangle(
        pos(x, y, x + w, y + h),
        radius=round(r * S),
        fill=fill,
        outline=stroke,
        width=max(1, round(th * S)),
    )


def line(x, y, a, b, c=LINE, th=1):
    pen.line(pos(x, y, a, b), c, width=max(1, round(th * S)))


def circle(x, y, r, c, stroke=None, th=1):
    pen.ellipse(
        pos(x - r, y - r, x + r, y + r), fill=c, outline=stroke, width=round(th * S)
    )


def arrow(x, y, a, b, c=BLUE, th=3, tip=10):
    v = math.atan2(b - y, a - x)
    line(x, y, a - tip * 0.6 * math.cos(v), b - tip * 0.6 * math.sin(v), c, th)
    pen.polygon(
        [pos(a, b)]
        + [
            pos(a - tip * math.cos(v + i), b - tip * math.sin(v + i))
            for i in (-0.52, 0.52)
        ],
        c,
    )


def tr(cn, en):
    return en if EN else cn


@lru_cache(None)
def font(style, size):
    path, index = faces[style]
    return ImageFont.truetype(path, round(size * S), index)


def text(x, y, content, size=22, c=NAVY, anchor="l", style=None):
    s = str(content)
    if style is None:
        style = "bold" if EN or s.isascii() else "cn"
    f = font(style, size)
    left, top, right, bottom = pen.textbbox((0, 0), s, font=f)
    u = {"l": left, "m": (right + left) / 2, "r": right}[anchor]
    pen.text((round(x * S - u), round(y * S - (top + bottom) / 2)), s, font=f, fill=c)


def fonts():
    cn = (
        glob.glob("/System/Library/AssetsV2/*/*/AssetData/PingFang.ttc")
        + glob.glob("/System/Library/Fonts/PingFang.ttc")
        + glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    )
    mac = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    mono = Path("/System/Library/Fonts/Menlo.ttc")
    bold = (str(mac), 1) if mac.exists() else ("DejaVuSans-Bold.ttf", 0)
    if not EN and not cn:
        raise RuntimeError("Install PingFang SC or Noto Sans CJK")
    return {
        "cn": (cn[0], 11 if "PingFang" in cn[0] else 2) if cn else bold,
        "bold": bold,
        "mono": (str(mono), 1) if mono.exists() else ("DejaVuSansMono-Bold.ttf", 0),
    }


def image_grid(m, x, y, pitch):
    k = len(m)
    box(x - 2, y - 2, k * pitch + 4, k * pitch + 4, "#FFFFFF", 3, LINE)
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            box(
                x + j * pitch,
                y + i * pitch,
                pitch - 0.35,
                pitch - 0.35,
                mix("#F0F1EB", NAVY, v / 255),
            )
