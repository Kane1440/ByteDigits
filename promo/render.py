"""Render the square ByteDigits short using the verified per-image scores."""

import glob
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor
import imageio_ffmpeg
from sound import effects

data = np.load(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
X, aligned, Y, P, B, Z = (data[k] for k in ("x", "aligned", "y", "p", "base", "z"))
source = str(data["source"])
EN = sys.argv[3] == "en"
lang = "EN" if EN else "ZH"
W = 1080
fps = 30
gif = "gif" in sys.argv
loop = "loop" in sys.argv or gif
duration = 8 if loop else 20
paper = "#F9F9F2"
ink = "#111420"
blue = "#2544F5"
green = "#007C68"
sub = "#565D6C"
line = "#C5C8CD"
lime = "#D0FF53"
salmon = "#FF643E"
dark = "#101526"
pale = "#AFB9D2"
ice = "#9EB2FF"
pal = {"b": blue, "g": green, "i": ink}
sans = "/System/Library/Fonts/HelveticaNeue.ttc"
mono = "/System/Library/Fonts/Menlo.ttc"
cn = (
    glob.glob("/System/Library/AssetsV2/*/*/AssetData/PingFang.ttc")[0]
    if not EN
    else sans
)
faces = {
    "b": (sans, 1),
    "m": (sans, 10),
    "r": (sans, 0),
    "n": (mono, 1),
    "o": (mono, 0),
    "c": (cn, 11),
    "l": (cn, 7),
}


def tr(a, b):
    return a if EN else b


def clip(x):
    return min(1, max(0, x))


def u(t, t0, d):
    return clip((t - t0) / d)


def smooth(x):
    return x * x * (3 - 2 * x)


def rise(x):
    return 1 - (1 - x) ** 4


def mix(a, b, k):
    return tuple(
        round((1 - k) * a0 + k * b0)
        for a0, b0 in zip(ImageColor.getrgb(a), ImageColor.getrgb(b))
    )


def rect(x, y, w, h, c):
    if w > 0 and h > 0:
        D.rectangle((round(x), round(y), round(x + w) - 1, round(y + h) - 1), fill=c)


@lru_cache(None)
def fnt(kind, size):
    return ImageFont.truetype(faces[kind][0], size * 2, index=faces[kind][1])


@lru_cache(1024)
def letter(s, kind, size, spacing):
    f = fnt(kind, size)
    w = int(2 * size + sum(f.getlength(ch) + spacing * 2 for ch in s))
    layer = Image.new("L", (w, 4 * size))
    d = ImageDraw.Draw(layer)
    x = size
    for ch in s:
        d.text((round(x), 2 * size), ch, font=f, fill=255, anchor="ls")
        x += f.getlength(ch) + 2 * spacing
    box = layer.getbbox()
    layer = layer.crop(box)
    return layer.resize(
        (max(1, round(layer.width / 2)), max(1, round(layer.height / 2))),
        Image.Resampling.LANCZOS,
    )


def txt(x, y, s, sz, c=ink, k="b", anchor="l", sp=None, opacity=1):
    if opacity <= 0:
        return
    if not EN and any("\u4e00" <= ch <= "\u9fff" for ch in s):
        k = "c" if k in ("b", "n") else "l"
    if sp is None:
        sp = round(sz * (-0.036 if k in "bmr" else -0.012 if k in "co" else 0), 2)
    la = letter(s, k, sz, sp)
    if opacity < 1:
        la = la.point(lambda i: round(i * opacity))
    left = round(x - {"l": 0, "c": 0.5, "r": 1}[anchor] * la.width)
    top = round(y - la.height / 2)
    canvas.paste(c, (left, top, left + la.width, top + la.height), la)
    return la.width


def hook(t, section):
    fg, bg, accent = (
        (paper, dark, lime)
        if section == 1
        else ((paper, blue, lime) if section == 2 else (ink, paper, blue))
    )
    for j, row in enumerate(("11110", "11001", "11110", "11001", "11110")):
        for i, val in enumerate(row):
            if val == "1":
                rect(60 + i * 9, 50 + j * 9, 8, 8, accent)
    txt(122, 72, "ByteDigits", 44, fg)
    txt(1020, 73, "MNIST  /  JELLY", 26, fg, "n", "r", 0.5)
    rect(60, 124, 960, 2, mix(bg, fg, 0.20))


def foot(t, section):
    fg, bg, accent = (
        (paper, dark, lime)
        if section == 1
        else ((paper, blue, lime) if section == 2 else (ink, paper, blue))
    )
    rect(60, 975, 960, 2, mix(bg, fg, 0.2))
    txt(60, 1020, "Kane1440", 26, fg, "n")
    for j in range(4):
        t0, t1 = cuts[j], cuts[j + 1]
        x = 823 + 51 * j
        rect(x, 1015, 43, 10, mix(bg, fg, 0.16))
        rect(x, 1015, round(43 * u(t, t0, t1 - t0)), 10, accent)


@lru_cache(180)
def bitmap(index, mode, scale, crop, pad):
    a = (aligned if mode else X)[index]
    if crop:
        yy, xx = np.where(a > 20)
        a = a[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    m = Image.fromarray(a).resize(
        (a.shape[1] * scale, a.shape[0] * scale), Image.Resampling.NEAREST
    )
    if pad:
        d = ImageDraw.Draw(m)
        for x in range(scale - 1, m.width, scale):
            d.line((x, 0, x, m.height), 0, width=pad)
        for y in range(scale - 1, m.height, scale):
            d.line((0, y, m.width, y), 0, width=pad)
    return m


def digit(i, x, y, scale, c, mode=0, crop=False, pad=0, k=1):
    m = bitmap(i, mode, scale, crop, pad)
    if k < 1:
        m = m.point(lambda w: round(w * k))
    left = round(x - m.width / 2)
    top = round(y - m.height / 2)
    canvas.paste(c, (left, top, left + m.width, top + m.height), m)


def arrow(x, y, w, c, th=4):
    rect(x - w / 2, y - th / 2, w, th, c)
    D.line(
        [(x + w / 2 - 13, y - 13), (x + w / 2, y), (x + w / 2 - 13, y + 13)],
        fill=c,
        width=th,
        joint="curve",
    )


hero = [(39, 48, 79), (2, 27, 17), (89, 56, 34), (5, 42, 0), (39, 48, 79)]


def cover(t):
    hook(t, 0)
    for j, x in enumerate([117, 278, 505]):
        q = t - j * 0.085
        n = sum(q > v for v in [0.21, 0.34, 0.47, 0.61])
        digit(hero[n][j], x, 297, 12, blue, crop=True, pad=1)
    txt(669 if EN else 685, 246, tr("bytes", "字节"), 137 if EN else 125, ink)
    txt(674, 375, "97.54%", 81, blue, sp=-1)
    rect(60, 466, 960, 2, ink)
    txt(60, 519, "j147.jelly", 32, ink, "n")
    txt(
        1020,
        519,
        tr("87 weight bytes", "权重占 87 字节")
        if 1.7 < t < 3.58
        else tr("weights included", "含全部权重"),
        31,
        (green if 1.7 < t < 3.58 else sub),
        "m",
        "r",
        -0.6,
    )
    code_panel(t)
    foot(t, 0)


def code_panel(t):
    end = source.index("‘")
    for i, ch in enumerate(source):
        x = 84 + i % 21 * 45.6
        y = 590 + (i // 21) * 53
        weight = 50 <= i < end
        c = green if weight else (blue if i < 16 or i >= end else ink)
        wave = t - 0.0075 * i
        if wave < 0:
            c = mix(c, paper, 0.35)
        elif wave < 0.15:
            rect(x - 21, y - 24, 43, 50, lime)
        if weight and 1.6 < t < 3.86:
            a = smooth(u(t, 1.6 + 0.006 * (i - 50), 0.23)) * (
                1 - smooth(u(t, 3.37 + 0.002 * (i - 50), 0.25))
            )
            rect(x - 22.8, y - 26, 46, 53, mix(paper, "#CBF5E7", a))
        txt(x, y, ch, 45, c, "n", "c")


cases = [3012, 3218, 950, 2035, 9944, 3906]


def corners(x, y, sz, c):
    for i in [-1, 1]:
        for j in [-1, 1]:
            a, b = x + sz * i / 2, y + sz * j / 2
            D.line((a - 22 * i, b, a, b, a, b - 22 * j), fill=c, width=3)


def machine(t):
    hook(t, 1)
    q = t - 4
    k = min(5, max(0, int((q - 0.15) / 1.08)))
    phase = q - 0.15 - k * 1.08
    idx = cases[k]
    assert B[idx] != P[idx] and P[idx] == Y[idx]
    txt(60, 193, tr("Six corrected predictions", "6 个纠错实例"), 54, paper)
    txt(1020, 195, "#%05d" % (idx + 1), 33, ice, "n", "r")
    for j, cx in enumerate([193, 540, 887]):
        corners(cx, 398, 265, lime if j == 2 else "#64718F")
        if j < 2:
            if j == 0:
                digit(idx, cx, 398, 9, paper, pad=1)
            else:
                shift = smooth(u(phase, 0.035, 0.365))
                raw = X[idx]
                axis = np.arange(-14, 14)
                moment = axis @ raw @ axis
                corrections = moment * axis // (38 * int(raw.sum()))
                mat = bitmap(idx, 0, 9, False, 1)
                for row, offset in enumerate(corrections):
                    segment = mat.crop((0, row * 9, 252, row * 9 + 9))
                    if segment.getbbox():
                        left = round(cx - 126 - offset * 9 * shift)
                        top = 272 + row * 9
                        canvas.paste(ice, (left, top, left + 252, top + 9), segment)
            scan = u(phase, 0.0 + j * 0.065, 0.31)
            if 0 < scan < 1:
                y = 268 + scan * 260
                for i in range(20):
                    rect(cx - 128, y - 20 + i, 256, 2, mix(dark, lime, i / 60))
                rect(cx - 128, y, 256, 3, lime)
        else:
            z = rise(u(phase, 0.15, 0.22))
            if phase < 0.15:
                txt(cx, 399, "–", 130, "#566381", "n", "c")
            txt(cx, 398 + 21 * (1 - z), str(P[idx]), 262, lime, "b", "c", opacity=z)
        txt(
            cx,
            575,
            [
                tr("28 × 28 input", "28 × 28 输入"),
                tr("Deskewed", "倾斜校正"),
                tr("Prediction", "预测结果"),
            ][j],
            32,
            paper if j != 2 else lime,
            "m",
            "c",
        )
    for j, cx in enumerate([366, 714]):
        arrow(cx, 399, 40, "#8391AD")
    rect(60, 633, 960, 2, "#363F54")
    txt(60, 688, tr("Class scores", "分类得分"), 32, paper)
    vals = Z[idx] / np.abs(Z[idx]).max()
    q = rise(u(phase, 0.06, 0.24))
    for i, v in enumerate(vals):
        x = 112 + i * 95
        active = i == P[idx]
        c = lime if active else ice if v > 0 else "#51618B"
        h = v * 98 * q
        rect(x - 29, min(819, 819 - h), 58, max(abs(h), 2), c)
        txt(x, 935, str(i), 29, lime if active else paper, "n", "c")
    rect(60, 818, 960, 2, "#98A5C8")
    txt(
        1020,
        686,
        "Solstice  " + str(B[idx]) + "   →   ByteDigits  " + str(P[idx]),
        27,
        lime,
        "n",
        "r",
        -0.5,
    )
    foot(t, 1)


cuts = [0, 4, 10.8, 15.4, 20]
counts = np.r_[0, np.cumsum(P == Y)]


def field(checked=False):
    tiles = Image.new("RGB", (600, 600), blue)
    dr = ImageDraw.Draw(tiles)
    for j in range(10000):
        x = j % 100 * 6
        y = j // 100 * 6
        ok = P[j] == Y[j]
        c = (paper if ok else "#FF713A") if checked else "#4A64EF"
        dr.rectangle((x, y, x + 4, y + 4), fill=c)
        if checked and not ok:
            dr.rectangle((x - 1, y - 1, x + 5, y + 5), fill=c, outline=ink)
    return tiles


cold = field()
hot = field(True)


def tally(t):
    hook(t, 2)
    q = t - cuts[2]
    txt(60, 215, tr("10,000 test digits", "10,000 张手写数字"), 87, paper)
    v = smooth(u(q, 0.24, 3.0))
    n = round(10000 * v)
    rows, part = divmod(n, 100)
    canvas.paste(cold, (60, 315))
    if rows:
        canvas.paste(hot.crop((0, 0, 600, rows * 6)), (60, 315))
    if part:
        canvas.paste(
            hot.crop((0, rows * 6, part * 6, rows * 6 + 6)), (60, 315 + rows * 6)
        )
    if n < 10000:
        rect(60, 315 + rows * 6, 600, 3, lime)
        rect(60 + part * 6, 309 + rows * 6, 6, 15, lime)
    values = [n, counts[n], n - counts[n]]
    for i, c in enumerate([lime, paper, "#FF8758"]):
        y = 350 + 219 * i
        if i:
            rect(714, y - 48, 306, 2, "#687EF8")
        rect(715, y - 11, 22, 22, c)
        txt(
            756,
            y,
            [tr("Tested", "已测试"), tr("Correct", "正确"), tr("Missed", "错误")][i],
            37,
            paper,
            "m",
        )
        txt(
            715,
            y + 86,
            format(values[i], ","),
            84 if i != 2 else 81,
            paper,
            "b",
            "l",
            -1.5,
        )
    foot(t, 2)


# One correctly recognized test image for every digit.
strip = [3, 39, 1, 18, 48, 8, 11, 79, 0, 7]
strip[8] = int(np.where((Y == 8) & (P == 8))[0][1])
assert [int(P[i]) for i in strip] == list(range(10))


def finish(t):
    hook(t, 3)
    q = t - cuts[3]
    for i, idx in enumerate(strip):
        a = rise(u(q, 0.02 + 0.055 * i, 0.39))
        digit(idx, 108 + 96 * i, 229 + (1 - a) * 35, 4, blue, crop=True, k=a)
    a = rise(u(q, 0.06, 0.44))
    txt(540, 454 + (1 - a) * 50, "97.54%", 269, ink, "b", "c", -2, opacity=a)
    txt(
        540,
        621,
        tr("MNIST accuracy in 147 bytes", "147 字节的 MNIST 准确率"),
        54,
        blue,
        "b",
        "c",
        opacity=a,
    )
    rect(60, 695, 960, 2, line)
    for i, (name, size, score) in enumerate(
        [("Solstice", 128, "9,718"), ("ByteDigits", 147, "9,754")]
    ):
        z = rise(u(q, 0.50 + 0.16 * i, 0.35))
        y = 756 + 75 * i + 20 * (1 - z)
        color = blue if i else sub
        txt(60, y, name, 44, color, "b", "l", opacity=z)
        txt(553, y, str(size) + tr(" bytes", " 字节"), 36, color, "m", "c", opacity=z)
        txt(1020, y, score + " / 10,000", 37, color, "n", "r", opacity=z)
    z = rise(u(q, 1.05, 0.36))
    rect(58, 891, round(956 * z), 62, lime)
    txt(
        540,
        922,
        tr("36 more correct predictions", "多认对了 36 张"),
        41,
        ink,
        "b",
        "c",
        opacity=rise(u(q, 1.23, 0.3)),
    )
    foot(t, 3)


backgrounds = [paper, dark, blue, paper]


def scene(t, idx):
    global canvas, D
    canvas = Image.new("RGB", (W, W), backgrounds[idx])
    D = ImageDraw.Draw(canvas)
    [cover, machine, tally, finish][idx](t)
    return canvas


def frame(t):
    idx = sum(t >= v for v in cuts[1:4])
    # A staggered strip wipe links the four scenes.
    end = cuts[idx + 1]
    if t < end - 0.36:
        return scene(t, idx)
    a = scene(t, idx)
    b = scene(end if idx < 3 else 0, (idx + 1) % 4)
    for k in range(12):
        amount = smooth(u(t, end - 0.36 + 0.012 * k, 0.20))
        y = round(1080 * (1 - amount))
        x = k * 90
        if y < 1080:
            a.paste(b.crop((x, y, x + 90, 1080)), (x, y))
            if y:
                ImageDraw.Draw(a).rectangle(
                    (x, y, x + 89, y + 10), fill=lime if idx != 2 else ink
                )
    return a


def demo(t):
    global canvas, D
    canvas = Image.new("RGB", (1080, 1080), paper)
    D = ImageDraw.Draw(canvas)
    order = [7, 4, 1, 8, 3, 5, 0, 9, 2, 6]
    stamp = (t + 0.4) % 8
    j = int(stamp / 0.8)
    phase = stamp % 0.8
    idx = strip[order[j]]
    prev = strip[order[j - 1]]
    txt(58, 84, "147 bytes", 89, ink)
    txt(
        1018,
        88,
        tr("97.54% on MNIST", "MNIST 准确率 97.54%"),
        51,
        blue,
        "b",
        "r",
        -0.45,
    )
    rect(60, 149, 960, 2, ink)
    corners(183, 282, 209, ink)
    digit(idx, 183, 282, 7, ink)
    for cx in [355, 725]:
        arrow(cx, 282, 45, sub)
        z = u(phase, 0.02 if cx == 355 else 0.17, 0.21)
        if 0 < z < 1:
            rect(cx - 30 + 50 * z, 277, 10, 10, blue)
    mat = small_features
    for i in range(87):
        x = 436 + (i % 10) * 21
        y = 190 + (i // 10) * 21
        v = smooth(u(phase, 0.035 + 0.012 * (i % 10), 0.15))
        score = (1 - v) * mat[prev, i] + v * mat[idx, i]
        color = mix(
            "#DFE1EB", blue if score > 0 else ink, min(1, abs(score) ** 0.52 * 1.48)
        )
        D.rounded_rectangle((x, y, x + 17, y + 17), radius=3, fill=color)
    op = rise(u(phase, 0.13, 0.17))
    if phase < 0.13:
        txt(893, 283, "–", 105, blue, "b", "c")
    else:
        txt(893, 283 + 12 * (1 - op), str(P[idx]), 256, blue, "b", "c", opacity=op)
    for cx, title in zip(
        [183, 540, 893],
        [
            tr("28 × 28 input", "28 × 28 输入"),
            tr("87 features", "87 个特征"),
            tr("Prediction", "预测结果"),
        ],
    ):
        txt(cx, 426, title, 32, ink, "m", "c")
    rect(60, 466, 960, 2, line)
    txt(60, 519, "j147.jelly", 32, ink, "n")
    txt(1020, 519, tr("weights included", "含全部权重"), 31, green, "m", "r", -0.6)
    code_panel(4)
    rect(60, 975, 960, 2, line)
    txt(60, 1020, "ByteDigits", 37, ink)
    txt(1019, 1020, "Kane1440", 27, sub, "n", "r")
    for k in range(10):
        rect(396 + k * 30, 1014, 21, 12, blue if j == k else "#D7D9E1")
    return canvas


def write_gif(path):
    """Make a compact README loop directly from uncompressed frames."""
    size = 800
    palette = demo(0).resize((size, size), Image.Resampling.LANCZOS).quantize(256)
    frames = []
    for i in range(100):
        frame = demo(i * 0.08).resize((size, size), Image.Resampling.LANCZOS)
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=80,
        disposal=1,
        optimize=True,
    )


def main():
    global small_features
    name = "ByteDigits-" + lang + ("-loop" if loop else "")
    if loop:
        small_features = data["features"]
        small_features /= np.abs(small_features).max(1, keepdims=True)
    if gif:
        write_gif(out / f"{name}.gif")
        return
    draw = demo if loop else frame
    if "proof" in sys.argv:
        sheet = Image.new("RGB", (1080, 1620), "white")
        for j, t in enumerate([0, 2.45, 4.87, 8.9, 14.23, 18.1]):
            im = frame(t)
            sheet.paste(
                im.resize((540, 540), Image.Resampling.LANCZOS),
                (j % 2 * 540, j // 2 * 540),
            )
        sheet.save(out / f"{name}-proof.png")
        return
    draw(0 if loop else 2.62).save(out / f"{name}-cover.png")
    sound = out / f"{name}-fx.wav"
    if not loop:
        effects(sound, duration)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1080",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(sound),
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-threads",
        "5",
        "-g",
        "60",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        str(out / f"{name}.mp4"),
    ]
    if loop:
        del cmd[cmd.index(str(sound)) - 1 : cmd.index(str(sound)) + 1]
        del cmd[cmd.index("-c:a") : cmd.index("-movflags")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(fps * duration):
            proc.stdin.write(draw(i / fps).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoder failed")
    if not loop:
        sound.unlink()


if __name__ == "__main__":
    main()
