"""Check every prediction of one frozen Raster4 program against explicit sums."""

import argparse
from hashlib import sha256
from io import BytesIO
import multiprocessing as mp
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data import mnist, qmnist50k
from research.ring import model, raster


def shifted(x, y):
    """One-pixel translations in all four directions, zero outside the image."""
    _, h, w = x.shape
    a = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    views = [a[:, i : i + h, j : j + w] for i, j in ((0, 1), (2, 1), (1, 0), (1, 2))]
    return np.concatenate(views), np.tile(y, 4)


def worker(args):
    raw, images = args
    return np.array([raster.run(raw, im) for im in images], dtype="B")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--mnist-c", type=Path)
    opts = p.parse_args()
    raw = model.ENTRY.read_bytes()
    print(model.ENTRY.name, len(raw), "bytes", sha256(raw).hexdigest(), flush=True)
    if len(raw) != model.SIZE:
        raise ValueError("Incorrect file length")
    geom = model.GEOMETRY
    w = geom.unpack(raw)
    print(
        "interpreter",
        len(Path(raster.__file__).read_bytes()),
        "bytes, separate",
        flush=True,
    )

    with mp.get_context("spawn").Pool(opts.jobs) as pool:

        def measure(name, images, labels):
            tasks = ((raw, images[i : i + 200]) for i in range(0, len(images), 200))
            pred = np.concatenate(pool.map(worker, tasks, chunksize=1))
            score = geom.features(images) @ w
            np.testing.assert_array_equal(pred, score.argmax(1))
            ties = int(
                ((score == score.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()
            )
            correct = int((pred == labels).sum())
            print(
                name,
                f"{correct}/{len(images)}",
                f"{correct / len(images):.4%}",
                "ties",
                ties,
                "checked",
                len(images),
                sha256(pred.tobytes()).hexdigest(),
                flush=True,
            )
            return correct

        x, y = mnist("test")
        measure("test", x, y)
        if opts.extra:
            a, b = mnist("train")
            measure("fit", a[:50000], b[:50000])
            measure("validation", a[50000:], b[50000:])
            measure("QMNIST", *qmnist50k())
            measure("shift", *shifted(x, y))
        if opts.mnist_c:
            hits = 0
            with ZipFile(opts.mnist_c) as archive:
                names = sorted(
                    k
                    for k in archive.namelist()
                    if k.endswith("/test_images.npy") and "identity" not in k
                )
                if len(names) != 15:
                    raise ValueError("Expected 15 corruptions")
                for name in names:
                    a = np.load(BytesIO(archive.read(name)), allow_pickle=False)
                    if a.shape != (10000, 28, 28, 1) or a.dtype != np.uint8:
                        raise ValueError(name)
                    hits += measure(Path(name).parent.name, a[..., 0], y)
            print("MNIST-C", f"{hits}/150000", f"{hits / 150000:.4%}")


if __name__ == "__main__":
    main()
