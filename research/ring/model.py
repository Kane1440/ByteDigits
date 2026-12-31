"""Ring classifier. Independent direct implementation and bytecode assembler."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Geometry:
    """Represent the operands in units of the Raster4 instruction set."""

    omit: tuple
    shear: int = 7
    sharpness: int = 6

    def __post_init__(self):
        if len(set(self.omit)) != len(self.omit) or not set(self.omit) <= set(
            range(15)
        ):
            raise ValueError("Invalid grid positions")
        if not (0 <= self.shear < 16 and 0 < self.sharpness < 16):
            raise ValueError("Invalid coordinate parameters")

    @property
    def width(self):
        return 2 * (15 - len(self.omit))

    def instructions(self):
        # Delete high indices first, so all addresses refer to the original grid.
        remove = "".join(f"b{j:x}" for j in sorted(self.omit, reverse=True))
        return f"56{self.shear:x}74182924a3546{self.sharpness:x}{remove}c"

    def assemble(self, w):
        if w.shape != (self.width, 10) or not np.isin(w, [0, 1]).all():
            raise ValueError("Expected one bit per channel and class")
        bits = "".join(str(int(b)) for b in w.T.ravel())
        payload = f"{int(bits, 2):0{len(bits) // 4}x}"
        code = self.instructions() + "da" + payload + "ef"
        return bytes.fromhex(code + ("0" if len(code) % 2 else ""))

    def unpack(self, raw):
        start = len(self.instructions()) + 2
        n = self.width * 10
        literal = raw.hex()[start : start + n // 4]
        if len(literal) * 4 != n:
            raise ValueError("Truncated literal")
        w = (
            np.fromiter(f"{int(literal, 16):0{n}b}", dtype=np.uint8)
            .reshape(10, self.width)
            .T
        )
        if self.assemble(w) != raw:
            raise ValueError("Program does not match its declared geometry")
        return w

    def extract(self, images, *, training=False):
        # For fitting, reproduce the float32 discovery path. Scoring uses float64.
        dtype = np.float32 if training else np.float64
        z = images.astype(dtype)
        if training:
            z /= 255
        b, i, j = np.nonzero(z)
        m = z[b, i, j]

        def total(values):
            return np.bincount(b, values, minlength=len(z))[b]

        mass = total(m)
        y = i - total(m * i) / mass
        x = j - total(m * j) / mass
        yy = total(m * y * y)
        x -= y * ((self.shear / 8) * total(m * y * x) / np.where(yy, yy, 1))

        def axis(t, n, gain):
            u = (t / (np.sqrt(total(m * t * t) / mass) + 0.5)).astype(dtype)
            # During the search we measured spacing as a fraction of grid size.
            if training:
                scale = 1.5 * 4 / 5
                ratio = gain * 5 / (1.5 * n)
                coord = u[:, None] * scale * ratio * n / 4
            else:
                coord = u[:, None] * gain
            d = coord - (np.arange(n, dtype=dtype) - (n - 1) / 2)
            return np.exp(-(self.sharpness / 4) * d * d)

        a = axis(x, 3, 1)
        c = axis(y, 5, 1.5)
        # Expand the second complex Fourier component directly, with no FFT.
        border = np.pad(z, ((0, 0), (2, 2), (2, 2)))

        def pair(dy, dx):
            return border[b, i + 2 + dy, j + 2 + dx] + border[b, i + 2 - dy, j + 2 - dx]

        signal = ((pair(0, 2) - pair(2, 0)) * m, (pair(1, 1) - pair(1, -1)) * m)
        f = np.zeros((len(z), 2, 5, 3), dtype=dtype)
        present, idx = np.unique(b, return_index=True)
        for channel, v in enumerate(signal):
            for row in range(5):
                f[present, channel, row] = np.add.reduceat(
                    (v * c[:, row])[:, None] * a, idx, axis=0
                )
        return np.delete(f.reshape(len(z), 2, 15), self.omit, axis=2).reshape(
            len(z), self.width
        )

    def features(self, images, *, training=False):
        return np.ascontiguousarray(
            np.concatenate(
                [
                    self.extract(images[i : i + 500], training=training)
                    for i in range(0, len(images), 500)
                ]
            )
        )


GEOMETRY = Geometry((7, 14))
SIZE = 46
ENTRY = HERE / f"ring{SIZE}.r4"
