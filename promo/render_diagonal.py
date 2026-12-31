"""Render the four stages of a Diagonal entry using one actual MNIST prediction."""

from pathlib import Path
import sys
import glob
import math
import argparse
from functools import lru_cache
import numpy as np
import jelly
from PIL import Image, ImageDraw, ImageFont, ImageColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import mnist  # noqa: E402
from research import diagonal as model  # noqa: E402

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


def prepare(path, record, idx):
    global \
        raw, \
        n, \
        digit, \
        weights, \
        mask, \
        input_img, \
        smoothed, \
        field, \
        channels, \
        scores, \
        bits, \
        slot, \
        point, \
        accuracy, \
        ID
    ID = idx
    raw = path.read_bytes()
    if len(raw) not in (81, 82):
        raise ValueError("Expected an 81 or 82 byte Diagonal program")
    n = 5 if len(raw) == 81 else 6
    old = model.PREFIX
    try:
        model.PREFIX = old.replace("þ5", f"þ{n}").replace("þ6", f"þ{n}")
        weights = model.unpack(raw)
    finally:
        model.PREFIX = old
    bits = 302 if n == 5 else 310
    mask = model.layout(bits)
    x, y = mnist("test")
    input_img = x[idx].astype(float)
    smoothed = input_img
    for _ in range(8):
        v = smoothed.T
        smoothed = v[1:] + v[:-1]
    smoothed = np.sqrt(smoothed)
    z = smoothed
    field = (z[:-1, :-1] - z[1:, 1:]) + 1j * (z[:-1, 1:] - z[1:, :-1])
    slot = (9, 19) if n == 5 else (7, 12)
    point = field[slot]
    channels = model.extract(x[idx : idx + 1], width=n)[0]
    scores = channels[: len(weights)] @ weights
    digit = int(scores.argmax())
    code = "".join(jelly.code_page[b] for b in raw)
    assert jelly.jelly_eval(code, [x[idx].tolist()]) == [digit] and digit == y[idx]
    report = record.read_text().splitlines()
    import hashlib

    assert report[0].endswith(hashlib.sha256(raw).hexdigest())
    accuracy = f"{int(report[1].split()[2].split('/')[0]) / 100:.2f}%"
    assert len(model.pack(weights, mask)) + 43 == len(raw)


def header(step, t):
    box(33, 20, 34, 34, BLUE, 7)
    for u, v in [(0, 0), (2, 0), (1, 1), (0, 2), (2, 2)]:
        box(39 + u * 8, 26 + v * 8, 5, 5, LIME if u == 1 else PAPER, 1)
    text(80, 37, "ByteDigits", 27)
    text(233, 37, "/", 22, LINE)
    text(256, 38, f"DIAGONAL{len(raw)}", 19, BLUE, style="mono")
    text(923, 38, f"MNIST   /   #{ID}", 18, GREY, "r", "mono")
    line(34, 73, 926, 73)
    for i in range(4):
        x = 34 + 225 * i
        line(x, 73, x + 217, 73, LINE, 3)
        if step > i or step == i and t > 0:
            line(x, 73, x + 217 * (1 if step > i else t), 73, BLUE, 4)
    text(35, 113, f"0{step + 1}", 31, BLUE, style="mono")
    titles = [
        tr("沿两条对角线，比较亮度", "Measure both diagonal differences"),
        tr(
            "方向相反的边缘，如何合在一起？", "Make opposite edges reinforce each other"
        ),
        tr("每个数字，挑选自己的特征", "Each digit selects its own features"),
        tr(
            "特征相加，得分最高的数字胜出",
            "Add the selected features. Highest score wins.",
        ),
    ]
    text(100, 112, titles[step], 35 if EN else 36)
    box(0, 535, 960, 65, NAVY)
    text(35, 568, tr("43 B  逻辑", "43 B  logic"), 21, PAPER)
    text(177, 568, "+", 22, "#A4ACC1")
    text(
        218,
        568,
        tr(f"{len(raw) - 43} B  权重", f"{len(raw) - 43} B  weights"),
        21,
        PAPER,
    )
    text(402, 568, "=", 23, "#A4ACC1")
    text(448, 568, f"{len(raw)} B", 28, LIME, style="mono")
    text(926, 568, "MNIST    " + accuracy, 21, PAPER, "r", "mono")


def image_grid(m, x, y, pitch, sel=False):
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
    if sel:
        a, b = slot
        u = x + b * pitch
        v = y + a * pitch
        box(u - 3, v - 3, pitch * 2 + 6, pitch * 2 + 6, None, 2, LIME, 5)
        box(u - 5, v - 5, pitch * 2 + 10, pitch * 2 + 10, None, 3, NAVY, 1.4)
        return u + pitch * 2 + 5, v + pitch


def label(x, s):
    text(x, 433, s, 20, GREY, "m")


def caption(s):
    text(480, 492, s, 23, NAVY, "m")


def focus(t):
    x, y = image_grid(smoothed, 44, 163, 10, True)
    for h in (182, 382):
        line(x, y, 359, h, "#91A3CE", 1.7)
    a, b = slot
    values = smoothed[a : a + 2, b : b + 2]
    for i in range(2):
        for j in range(2):
            u = 359 + 101 * j
            v = 182 + 101 * i
            val = values[i, j]
            box(u, v, 98, 98, mix("#F0F1EB", NAVY, val / 255), 4)
            text(
                u + (19 if j == 0 else 80),
                v + (20 if i == 0 else 78),
                round(val),
                18,
                "white" if val > 118 else NAVY,
                "m",
                "mono",
            )
    for j, c in enumerate((BLUE, ORANGE)):
        a, b = 416 + 86 * j, 239
        u, v = 502 - 86 * j, 325
        k = ease((t - 0.06 - 0.32 * j) / 0.26)
        line(a, b, u, v, "white", 9)
        line(a, b, a + (u - a) * k, b + (v - b) * k, c, 5)
        circle(a, b, 7, c, "white", 2)
        circle(a + (u - a) * k, b + (v - b) * k, 7, c, "white", 2)
        y = 225 + 112 * j
        text(
            643,
            y - 23,
            tr(["主对角线", "副对角线"][j], ["Main diagonal", "Other diagonal"][j]),
            19,
            c,
        )
        i, other = int(round(values[0, j])), int(round(values[1, 1 - j]))
        text(
            643,
            y + 17,
            f"{i} − {other} = {i - other:+d}" if k > 0.9 else f"{i} − {other}",
            24,
            c if k > 0.9 else GREY,
            style="mono",
        )
    label(164, tr("平滑后  24 × 24", "Smoothed  24 × 24"))
    label(459, tr("局部放大  2 × 2", "One  2 × 2  cell"))
    label(769, tr("亮度差（近似值）", "Differences, rounded"))
    caption(
        tr(
            "每个小格都计算两组差值，合成一个复数 w。",
            "Two differences in each cell form one complex number w.",
        )
    )


def compass(x, y, r, angle, c, reverse=False):
    circle(x, y, r, "white", LINE, 2)
    for k in range(8):
        a = k * math.pi / 4
        line(
            x + (r - 8) * math.cos(a),
            y + (r - 8) * math.sin(a),
            x + r * math.cos(a),
            y + r * math.sin(a),
            LINE,
            2,
        )
    line(x - r + 10, y, x + r - 10, y, LINE)
    line(x, y - r + 10, x, y + r - 10, LINE)
    a = angle + (math.pi if reverse else 0)
    arrow(x, y, x + (r - 14) * math.cos(a), y - (r - 14) * math.sin(a), c, 5, 15)
    circle(x, y, 5, c)


def fold(t):
    phi = np.angle(point)
    k = ease((t - 0.18) / 0.46)
    for j, c in enumerate([BLUE, ORANGE]):
        y = 213 + j * 146
        compass(178, y, 59, phi, c, bool(j))
        text(80, y, ("−" if j else "") + "w", 28, c, "m", "mono")
        line(250, y, 337, y, c, 2)
        line(337, y, 405, 286, c, 2)
        circle(250 + 155 * k, y + (286 - y) * max(0, (155 * k - 87) / 68), 5, c)
    circle(438, 286, 37, NAVY)
    text(438, 286, "w²", 31, LIME, "m")
    arrow(482, 286, 577, 286, GREY, 3, 13)
    compass(729, 282, 106, phi * (1 + k), BLUE)
    a = (phi + math.pi) * (1 + k)
    arrow(729, 282, 729 + 92 * math.cos(a), 282 - 92 * math.sin(a), ORANGE, 2.5, 12)
    label(165, tr("同一笔画的两侧", "Opposite edges"))
    label(438, tr("复数平方", "Square"))
    label(729, "w² = (−w)²")
    caption(
        tr(
            "复数平方让角度翻倍。相差 180° 的两条边缘，指向同一个方向。",
            "Squaring doubles the angle. A 180° difference becomes a full turn.",
        )
    )


def field_image(x, y, pitch, sweep):
    a = abs(field)
    m = a.max()
    box(x, y, pitch * 23, pitch * 23, NAVY, 7)
    for i, j in zip(*np.where(a > m * 0.075)):
        g = field[i, j]
        phi = math.atan2(g.imag - g.real, g.real + g.imag)
        u = x + (j + 0.5) * pitch
        v = y + (i + 0.5) * pitch
        r = 0.47 * pitch
        dx = r * math.cos(phi)
        dy = r * math.sin(phi)
        line(
            u - dx,
            v - dy,
            u + dx,
            v + dy,
            mix("#343D66", LIME, (a[i, j] / m) ** 0.65),
            2.4,
        )
    if sweep < 1:
        v = y + 23 * pitch * sweep
        line(x, v, x + 23 * pitch, v, "white", 2)


def project(t):
    field_image(35, 184, 9, ease(t / 0.67))
    arrow(255, 286, 297, 286, GREY, 2.4)
    vals = channels.reshape(n, n, 2)
    d = 170 / n
    text(400, 174, tr("上实部 · 下虚部", "Real / imaginary"), 17, GREY, "m")
    for i in range(n):
        for j in range(n):
            for k in range(2):
                value = vals[i, j, k]
                x = 315 + j * d
                y = 202 + (i + 0.5 * k) * d
                box(
                    x,
                    y,
                    d - 2,
                    d / 2 - 1.3,
                    mix(
                        "#E5E8EC",
                        BLUE if value > 0 else ORANGE,
                        (abs(value) / np.max(abs(vals))) ** 0.55,
                    ),
                    2,
                )
    arrow(500, 286, 540, 286, GREY, 2.4)
    selected = int(min(9, 10 * t / 0.68)) if t < 0.68 else digit
    for i in range(10):
        yy = 178 + i * 22
        hot = i == selected
        if hot:
            box(554, yy - 2, 373, 21, NAVY, 4)
        text(570, yy + 8, i, 16, LIME if hot else GREY, "m", "mono")
        for j in range(31):
            if not mask[j, i]:
                continue
            clr = (
                (LIME if hot else BLUE)
                if weights[j, i]
                else ("#434E67" if hot else "#D9DDE9")
            )
            box(590 + 10.7 * j, yy + 2, 8.6, 12.5, clr, 1)
    label(138, tr("笔画方向", "Stroke directions"))
    label(400, tr(f"{n} × {n} 正弦投影", f"{n} × {n} sine grid"))
    label(741, tr(f"{bits} 个二值权重", f"{bits} binary weights"))
    caption(
        tr(
            "每行对应一个数字。高亮行里，亮绿色表示选中，灰色表示跳过。",
            "One row per digit. Green selects a feature. Gray skips it.",
        )
    )


def result(t):
    k = ease((t - 0.01) / 0.42)
    image_grid(input_img, 42, 180, 8)
    base = 386
    width = 310
    if scores.min() < 0:
        base = 427
        width = 269
    line(base, 161, base, 411, LINE, 2)
    for i, s in enumerate(scores):
        y = 172 + i * 25
        selected = i == digit
        color = BLUE if selected else GREY
        text(329, y, i, 18, color, "m", "mono")
        val = width * s / scores.max() * k
        if abs(val) > 1:
            box(
                base + min(0, val),
                y - 7,
                abs(val),
                14,
                BLUE if selected else ("#9BA9CF" if val > 0 else ORANGE),
                2,
            )
    box(747, 193, 169, 188, BLUE, 13)
    text(831, 282, str(digit) if t > 0.46 else "?", 121, LIME, "m", "bold")
    label(154, tr("原始输入  28 × 28", "Raw input  28 × 28"))
    label(501, tr("十个数字的相对得分", "Class scores"))
    label(832, tr("预测结果", "Prediction"))
    caption(
        tr(
            f"模型选中了 {int(weights[:, digit].sum())} 个特征为数字 {digit} 打分。",
            f"Digit {digit} wins with a sum of {int(weights[:, digit].sum())} selected features.",
        )
    )


def frame(step, t):
    global pen
    image = Image.new("RGB", pos(W, H), PAPER)
    pen = ImageDraw.Draw(image)
    header(step, t)
    (focus, fold, project, result)[step](t)
    return image.resize((W, H), Image.Resampling.LANCZOS)


def render(lang, out, preview):
    global EN, faces
    EN = lang == "EN"
    faces = fonts()
    font.cache_clear()
    prefix = f"Diagonal{len(raw)}-{lang}"
    out.mkdir(exist_ok=True, parents=True)
    samples = [frame(i, 0.88) for i in range(4)]
    if preview:
        for i, s in enumerate(samples):
            s.save(out / f"{prefix}-{i}.png")
        return
    atlas = Image.new("RGB", (W, H * 4))
    for i, s in enumerate(samples):
        atlas.paste(s, (0, i * H))
    palette = atlas.quantize(colors=192)
    frames = []
    durations = []
    for i, count in enumerate([34, 34, 39, 29]):
        for j in range(count):
            t = j / (count - 1)
            frames.append(
                frame(i, t).quantize(palette=palette, dither=Image.Dither.NONE)
            )
            durations.append(560 if j == count - 1 else 100)
    frames[0].save(
        out / f"{prefix}.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=durations,
        optimize=False,
        disposal=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry", type=Path, default=ROOT / "entries/diagonal81.jelly")
    p.add_argument("--record", type=Path, default=ROOT / "results/diagonal.txt")
    p.add_argument("--out", type=Path, default=ROOT / "promo/media")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--lang", nargs="+", choices=["ZH", "EN"], default=["ZH", "EN"])
    args = p.parse_args()
    prepare(args.entry, args.record, 7114 if args.entry.stat().st_size == 81 else 6828)
    for lang in args.lang:
        render(lang, args.out, args.preview)
