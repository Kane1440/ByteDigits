"""Verify the real Jelly files, including the byte count, ties, and reproducible scores."""

import argparse
from hashlib import sha256
from io import BytesIO
import multiprocessing as mp
from pathlib import Path
from zipfile import ZipFile

import jelly
import numpy as np
from research import diagonal, j147
from data import ROOT, mnist, qmnist50k


def start(raw):
    global chain
    text = "".join(jelly.code_page[c] for c in raw).replace("¶", "\n")
    chain = jelly.parse_code(text)[-1]


def interpret(batch):
    out = []
    for x in batch:
        answer = jelly.variadic_chain(chain, [x.tolist()])
        while isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]
        out.append(answer if type(answer) is int and 0 <= answer <= 9 else 255)
    return out


def check(raw, images, expected, jobs):
    batches = [images[i : i + 50] for i in range(0, len(images), 50)]
    if jobs == 1 or len(batches) < 3:
        start(raw)
        results = list(map(interpret, batches))
    else:
        with mp.Pool(jobs, initializer=start, initargs=(raw,)) as pool:
            results = pool.map(interpret, batches, chunksize=1)
    np.testing.assert_array_equal(np.concatenate(results), expected[: len(images)])


def evaluate(tag, x, y, entries, compare, jobs):
    z = None
    for name, raw, w in entries:
        if len(raw) == 147:
            f = j147.batched(x)
        else:
            if z is None:
                z = diagonal.features(x)
            f = z
        pred = diagonal.predict(f, w)
        if compare:
            check(raw, x[:compare], pred, jobs)
        print(
            name,
            tag,
            f"{sum((pred == y).tolist())}/{len(y)}",
            f"{(pred == y).mean():.3%}",
            "ties",
            int((pred == 255).sum()),
            "Jelly checked",
            min(compare, len(y)),
            "predictions",
            sha256(pred.tobytes()).hexdigest(),
            flush=True,
        )


def shifted(x, y):
    # Translate by one pixel, zero padding the exposed border in all four cases.
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    return (
        np.concatenate(
            [
                padded[:, i : i + 28, j : j + 28]
                for i, j in ((0, 1), (2, 1), (1, 0), (1, 2))
            ]
        ),
        np.tile(y, 4),
    )


def corruptions(path, entries, full, jobs):
    # Read just the 15 test splits in the benchmark order. ZipFile checks each CRC.
    _, labels = mnist("test")
    counts = {name: 0 for name, _, _ in entries}
    with ZipFile(path) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.endswith("/test_images.npy") and "identity" not in n
        )
        if len(names) != 15:
            raise ValueError("Expected exactly 15 MNIST-C test sets excluding identity")
        for part in names:
            x = np.load(BytesIO(archive.read(part)), allow_pickle=False)
            if x.shape != (10000, 28, 28, 1) or x.dtype != np.uint8:
                raise ValueError(f"Unexpected images in {part}")
            x = x[..., 0]
            for name, raw, w in entries:
                z = j147.batched(x) if len(raw) == 147 else diagonal.features(x)
                pred = diagonal.predict(z, w)
                n = len(x) if full else 16
                check(raw, x[:n], pred, jobs)
                hits = int((pred == labels).sum())
                counts[name] += hits
                print(
                    name,
                    Path(part).parent.name,
                    f"{hits}/{len(x)}",
                    "Jelly checked",
                    n,
                    sha256(pred.tobytes()).hexdigest(),
                    flush=True,
                )
    for name, hits in counts.items():
        print(name, "MNIST-C", f"{hits}/150000", f"{hits / 150000:.3%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--size",
        nargs="+",
        type=int,
        choices=[81, 147],
        default=[81],
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Check every prediction in the selected test split with Jelly",
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--source", action="store_true", help="Decode the file for reading and exit"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--mnist-c", type=Path, metavar="ZIP", help="Evaluate 15 MNIST-C test splits"
    )
    mode.add_argument(
        "--qmnist", action="store_true", help="Only evaluate QMNIST extra"
    )
    mode.add_argument(
        "--extra",
        action="store_true",
        help="Also evaluate training, QMNIST extra and one-pixel shifts via NumPy",
    )
    args = p.parse_args()
    entries = []
    for size in args.size:
        name = "j147.jelly" if size == 147 else f"diagonal{size}.jelly"
        path = ROOT / "entries" / name
        raw = path.read_bytes()
        if len(raw) != size:
            raise ValueError(f"Wrong file length for {path.name}")
        model = j147 if size == 147 else diagonal
        entries.append((path.name, raw, model.unpack(raw)))
        print(path.name, len(raw), "bytes", sha256(raw).hexdigest(), flush=True)
        if args.source:
            print("".join(jelly.code_page[c] for c in raw))
    if args.source:
        return
    if args.mnist_c:
        corruptions(args.mnist_c, entries, args.full, args.jobs)
        return
    if args.qmnist:
        x, y = qmnist50k()
        evaluate("extra", x, y, entries, len(x) if args.full else 64, args.jobs)
        return
    x, y = mnist("test")
    evaluate("test", x, y, entries, len(x) if args.full else 64, args.jobs)
    if args.extra:
        evaluate("train", *mnist("train"), entries, 0, args.jobs)
        evaluate("extra", *qmnist50k(), entries, 64, args.jobs)
        evaluate("shift", *shifted(x, y), entries, 0, args.jobs)


if __name__ == "__main__":
    main()
