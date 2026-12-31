"""Reproduce the selected run from training images only."""

import argparse
from pathlib import Path

import numpy as np

from data import ROOT, mnist
from research.ring import model, search


def fit(x, y, geom, seed, rounds):
    f = geom.features(x, training=True)
    return search.optimize(f, y, seed, rounds)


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
