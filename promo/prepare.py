"""Collect exact Jelly inputs and scores for the ByteDigits animation."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_jelly import BASE, ENTRY, mnist, unpack, batched, sine_weights


def data(entry):
    src, div, codes = unpack(entry)
    f = batched(x, div)[:, : len(codes)]
    return src, div, f @ sine_weights()[codes], f


if __name__ == "__main__":
    x, y = mnist("test")
    src, div, z, features = data(ENTRY)
    _, _, ref, _ = data(BASE)
    p = z.argmax(1)
    base = ref.argmax(1)
    axis = np.arange(-14, 14)
    offsets = (
        (axis @ x @ axis)[:, None]
        * axis
        // (div * x.sum((1, 2), dtype=np.int64)[:, None])
    )
    aligned = np.take_along_axis(x, (np.arange(28) + offsets[:, :, None]) % 28, axis=2)
    assert len(src) == 147 and (p == y).sum() == 9754 and (base == y).sum() == 9718
    np.savez_compressed(
        sys.argv[1],
        x=x,
        y=y,
        p=p,
        base=base,
        aligned=aligned,
        z=z,
        source=src,
        features=features.astype("f"),
    )
