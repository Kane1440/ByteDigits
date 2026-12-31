"""Reproduce the selected run from training images only."""

import argparse
from pathlib import Path
import sys

import numpy as np

from data import ROOT, mnist
from research.ring import model

sys.path.insert(0, str(ROOT / "research"))
import train_diagonal as search  # noqa: E402


def fit(x, y, geom, seed, rounds, focus="margin"):
    f = geom.features(x, training=True)
    bank = search.optimize(
        f, y, 10 * geom.width, seed, rounds, focus=focus, raw_bits=True
    )
    return bank[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / ".cache" / "retrained")
    args = p.parse_args()
    search.init_kernel()
    x, y = mnist("train")
    geom = model.GEOMETRY
    weights = fit(x[:50000], y[:50000], geom, 312, 550)
    data = geom.assemble(weights)
    if len(data) != model.SIZE:
        raise ValueError("Unexpected program size")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / model.ENTRY.name
    path.write_bytes(data)
    val = geom.features(x[50000:]) @ weights
    print(
        path,
        len(data),
        "bytes",
        int(np.sum(np.argmax(val, axis=1) == y[50000:])),
        "/ 10000 validation",
    )


if __name__ == "__main__":
    main()
