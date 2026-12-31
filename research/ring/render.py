"""Replay a single Ring46 decision using measured pixel values and classifier bits."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data import mnist
from research.ring import drawing as art
from research.ring.drawing import (
    W,
    H,
    BLUE,
    ORANGE,
    NAVY,
    GREY,
    PAPER,
    LINE,
    LIME,
    text,
    tr,
    line,
    circle,
    arrow,
    box,
    pos,
    ease,
    mix,
)
from research.ring import model, raster

WHITE = "#FFFFFF"
FAINT = "#E9EBF0"
TEAL = "#057464"
SITES = [k for k in range(15) if k not in model.GEOMETRY.omit]


class Example:
    def __init__(self):
        images, labels = mnist("test")
        self.image = images[61]
        raw = model.ENTRY.read_bytes()
        self.bits = model.GEOMETRY.unpack(raw)
        self.f = model.GEOMETRY.extract(self.image[None])[0]
        self.s = self.f @ self.bits
        self.before = self.s - self.f[12] * self.bits[12]
        self.point = (20, 11)
        self.neighbors = raster.run(bytes.fromhex("82"), self.image)[20, 11, 0].astype(
            int
        )
        self.center = int(self.image[self.point])
        np.testing.assert_allclose(self.s, raster.run(raw[:-1], self.image))
        assert raster.run(raw, self.image) == labels[61] == 8
        assert self.before.argmax() == 9
        assert SITES[12] == 13 and tuple(self.bits[12, 8:]) == (1, 0)
        assert tuple(self.neighbors) == (254, 207, 0, 206, 254, 127, 13, 204)
        assert self.center == 254

    def header(self, scene, t):
        text(36, 32, "ByteDigits", 22)
        text(166, 32, "/  Ring46", 19, BLUE, style="mono")
        text(
            926,
            32,
            "MNIST   #0061     /     0%d / 04" % (scene + 1),
            16,
            GREY,
            "r",
            "mono",
        )
        line(36, 60, 924, 60, LINE, 3)
        line(36, 60, 36 + 888 * (scene + t) / 4, 60, BLUE, 3)
        titles = [
            tr("是 8 还是 9？看最下面这一笔", "What makes this an 8 instead of a 9?"),
            tr("每个位置，只记两种方向差", "Keep two direction contrasts at each site"),
            tr(
                "只加回一个数，9 就变成了 8",
                "One feature changes the verdict from 9 to 8",
            ),
            tr(
                "十个数字的开关，只占 32.5 字节",
                "All ten sets of switches fit in 32.5 bytes",
            ),
        ]
        text(36, 107, titles[scene], 34)

    def footer(self, first, last):
        box(0, 497, W, 103, NAVY)
        text(39, 528, first, 22, WHITE)
        text(39, 568, last, 19, LIME)

    def pixel(self, t):
        art.image_grid(self.image, 39, 164, 10)
        cy, cx = self.point
        x, y = 44 + cx * 10, 169 + cy * 10
        line(x + 26, y - 26, 373, 181, "#8F9ADF", 1.5)
        line(x + 26, y + 26, 373, 421, "#8F9ADF", 1.5)
        box(x - 26, y - 26, 52, 52, None, 5, BLUE, 3)
        circle(x, y, 5, LIME, BLUE, 1.5)
        text(179, 465, tr("原图   28 × 28", "Input   28 x 28"), 18, GREY, "m")
        # The eight offsets keep image coordinates, with positive y down.
        offsets = list(raster.circle(2))
        for n, (u, v) in enumerate(offsets):
            u0, v0 = offsets[(n + 1) % 8]
            line(492 + 51 * u, 301 + 51 * v, 492 + 51 * u0, 301 + 51 * v0, LINE, 2)
        for n, (u, v) in enumerate(offsets):
            order = (0, 4, 2, 6, 5, 1, 3, 7).index(n)
            amount = ease((t - 0.09 * order) * 9)
            color = BLUE if n % 2 == 0 else TEAL
            tx, ty = 492 + 51 * u, 301 + 51 * v
            box(tx - 23, ty - 21, 46, 42, mix(FAINT, color, amount), 7)
            if amount > 0.15:
                text(tx, ty, self.neighbors[n], 18, WHITE, "m", "mono")
        box(469, 280, 46, 42, LIME, 7)
        text(492, 301, self.center, 18, NAVY, "m", "mono")
        text(492, 465, tr("中心亮度 254", "Center intensity 254"), 18, GREY, "m")
        for i, (title, equation, val, col) in enumerate(
            [
                (tr("横向减纵向", "Horizontal - vertical"), "508 - 13", "+495", BLUE),
                (tr("两条对角线相减", "Diagonal difference"), "334 - 410", "-76", TEAL),
            ]
        ):
            ty = 186 + i * 151
            text(672, ty, title, 21, col)
            text(672, ty + 39, equation, 21, GREY, style="mono")
            if t > 0.33 + i * 0.36:
                text(672, ty + 86, val, 42, col, style="mono")
        self.footer(
            tr(
                "在这个点，左右两端亮度之和是 508，上下两端只有 13。",
                "At the marked pixel, left and right sum to 508. Up and down sum to 13.",
            ),
            tr(
                "横向笔画更明显。两个差值都要乘以中心亮度，再按位置汇总。",
                "The stroke runs across. Multiply both differences by the center intensity before pooling.",
            ),
        )

    def grid(self, t):
        art.image_grid(self.image, 39, 180, 9)
        circle(39 + 11.5 * 9, 180 + 20.5 * 9, 6, LIME, BLUE, 2)
        text(
            165,
            461,
            tr("按重心和倾斜校正位置", "Align by mass and slant"),
            17,
            GREY,
            "m",
        )
        arrow(309, 307, 364, 307, BLUE, 3, 11)
        scale = np.max(np.abs(self.f))
        for ch, color in enumerate([BLUE, TEAL]):
            x = 393 + 282 * ch
            text(
                x + 117,
                166,
                [
                    tr("横竖差", "Horizontal - vertical"),
                    tr("斜向差", "Diagonal difference"),
                ][ch],
                19,
                color,
                "m",
            )
            for k in range(15):
                u = x + 80 * (k % 3)
                v = 193 + 56 * (k // 3)
                if k in model.GEOMETRY.omit:
                    box(u, v, 76, 52, FAINT, 6)
                    line(u + 30, v + 18, u + 46, v + 34, "#99A3B5", 2)
                    line(u + 46, v + 18, u + 30, v + 34, "#99A3B5", 2)
                    continue
                j = SITES.index(k)
                amount = ease((t - 0.048 * j) * 6)
                val = self.f[ch * 13 + j]
                a = 0.11 + 0.89 * abs(val) / scale
                fill = mix(FAINT, color, amount * a)
                box(u, v, 76, 52, fill, 6)
                if amount > 0.25:
                    text(
                        u + 38,
                        v + 26,
                        f"{val / 1000:+.0f}",
                        18,
                        WHITE if a * amount > 0.60 else NAVY,
                        "m",
                        "mono",
                    )
                if k == 13 and ch == 0 and t > 0.72:
                    box(u - 1, v - 1, 78, 54, None, 6, NAVY, 3)
                    box(u + 16, v + 43, 44, 4, LIME, 1)
        self.footer(
            tr(
                "每个点对附近格子贡献更大。删去两个位置后，还有 13 × 2 个数。",
                "Each pixel contributes more to nearby sites. Dropping two sites leaves 13 x 2 values.",
            ),
            tr(
                "表中数值以千为单位。底部中间的横竖差约为 +663,808。",
                "Tables in thousands. The bottom-middle horizontal contrast is about +663,808.",
            ),
        )

    def decision(self, t):
        # This is a controlled omission, with the other 25 features held fixed.
        show = t >= 0.5
        amt = ease((t - 0.5) * 3.6)
        selected = 12
        start = 95
        step = 30

        def xx(i):
            return start + i * step + 16 * (i >= 13)

        for ch, title in enumerate(
            [
                tr("13 个横竖差", "13 axial contrasts"),
                tr("13 个斜向差", "13 diagonal contrasts"),
            ]
        ):
            text(xx(ch * 13 + 6) + 13, 168, title, 18, GREY, "m")
        for digit, ink in [(8, BLUE), (9, ORANGE)]:
            y = 197 + 45 * (digit - 8)
            text(48, y + 14, digit, 29, ink, "m")
            for j, b in enumerate(self.bits[:, digit]):
                on = b and (j != selected or show)
                c = ink if on else FAINT
                box(xx(j), y, 26, 28, c, 4)
                text(xx(j) + 13, y + 14, int(b), 16, WHITE if on else GREY, "m", "mono")
        x = xx(selected)
        box(x - 3, 191, 32, 85, None, 6, NAVY, 2)
        arrow(x + 13, 302, x + 13, 280, BLUE, 2.5, 9)
        text(x + 13, 320, tr("第 13 项", "Feature 13"), 16, BLUE, "m")
        text(45, 319, tr("1 计入    0 跳过", "1 include    0 skip"), 17, GREY)
        text(
            911,
            319,
            tr("加回底部横竖差", "Restore bottom contrast")
            if show
            else tr("暂时去掉这一项", "Omit this feature"),
            19,
            NAVY,
            "r",
        )
        s = self.before * (1 - amt) + self.s * amt
        for d, color in [(8, BLUE), (9, ORANGE)]:
            y = 373 + 59 * (d - 8)
            text(50, y, d, 32, color, "m")
            box(93, y - 14, 576, 28, FAINT, 5)
            box(93, y - 14, 576 * s[d] / self.s[8], 28, color, 5)
            text(822, y, f"{s[d]:,.0f}", 22, NAVY, "r", "mono")
        box(845, 355, 74, 96, NAVY, 8)
        text(882, 402, int(np.argmax(s)), 56, LIME, "m")
        self.footer(
            tr(
                "这一项的开关，8 是 1，9 是 0。其他 25 项保持原值。",
                "For this feature, 8 has a 1 and 9 has a 0. The other 25 values stay fixed.",
            ),
            tr(
                "加回后，8 从落后 246,304 分到领先 417,504 分。图中只展示这两类。",
                "The gap goes from -246,304 to +417,504. Only the two leading scores are shown.",
            ),
        )

    def packing(self, t):
        text(
            49,
            165,
            tr("训练选出的 260 个开关", "260 switches selected in training"),
            20,
        )
        for d in range(10):
            y = 202 + d * 26
            color = BLUE if d == 8 else ORANGE if d == 9 else NAVY
            text(53, y, d, 16, color, "m", "mono")
            for i, val in enumerate(self.bits[:, d]):
                x = 78 + 18 * i + 6 * (i >= 13)
                lit = (26 * d + i) < round(ease(t * 1.45) * 260)
                box(x, y - 8, 15, 16, (color if val else LINE) if lit else FAINT, 2)
        text(78, 466, tr("深色为 1，浅色为 0", "Dark = 1    Light = 0"), 16, GREY)
        line(585, 154, 585, 467, LINE, 1.5)
        for k, (label, n) in enumerate(
            [
                (tr("权重", "Weights"), "260"),
                (tr("指令与参数", "Code + operands"), "104"),
                (tr("补齐", "Padding"), "4"),
            ]
        ):
            y = 177 + 51 * k
            text(620, y, label, 19, GREY)
            text(914, y, n + " b", 21, NAVY, "r", "mono")
        line(620, 313, 915, 313, LINE, 2)
        if t > 0.44:
            text(620, 353, "368 bits", 24, BLUE, style="mono")
            text(620, 413, "46 bytes", 58, BLUE)
        self.footer(
            tr(
                "10,000 张 MNIST 测试图，答对 9,574 张，准确率 95.74%。",
                "Ring46 gets 9,574 of 10,000 MNIST test images right. Accuracy is 95.74%.",
            ),
            tr(
                "46 字节包含全部权重。自定义 Raster4 解释器另计 4,580 字节。",
                "All weights are included. The custom Raster4 interpreter adds 4,580 bytes separately.",
            ),
        )

    def frame(self, scene, t):
        img = Image.new("RGB", pos(W, H), PAPER)
        art.pen = ImageDraw.Draw(img)
        self.header(scene, t)
        (self.pixel, self.grid, self.decision, self.packing)[scene](t)
        return img.resize((W, H), Image.Resampling.LANCZOS)

    def render(self, lang, out, preview):
        art.EN = lang == "EN"
        art.faces = art.fonts()
        art.font.cache_clear()
        out.mkdir(parents=True, exist_ok=True)
        prefix = out / f"Ring46-{lang}"
        atlas = Image.new("RGB", (W, H * 4))
        for i in range(4):
            im = self.frame(i, 1)
            if preview:
                im.save(f"{prefix}-{i}.png")
            atlas.paste(im, (0, i * H))
        if preview:
            self.frame(2, 0).save(f"{prefix}-omit.png")
            return
        pal = atlas.quantize(colors=224)
        frames, delays = [], []
        for scene, n in enumerate((34, 30, 36, 27)):
            for k in range(n):
                frame = self.frame(scene, k / (n - 1))
                frames.append(frame.quantize(palette=pal, dither=Image.Dither.NONE))
                delays.append(1450 if k == n - 1 else 120)
        frames[0].save(
            f"{prefix}.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=delays,
            optimize=False,
            disposal=1,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--out", type=Path, default=model.HERE)
    parser.add_argument("--lang", nargs="+", choices=("ZH", "EN"), default=["ZH", "EN"])
    args = parser.parse_args()
    e = Example()
    for lang in args.lang:
        e.render(lang, args.out, args.preview)
