"""Evaluate the two trusted Jelly entries. Use --full to check every digit in Jelly."""

import argparse
import math
import multiprocessing
import sys
import jelly
import numpy as np
from data import ROOT, mnist, qmnist50k

BASE = ROOT / "baselines/solstice128.jelly"
ENTRY = ROOT / "entries/j147.jelly"
PREFIX = "14ŒRḋḋ⁸×ʋ:"
MIDDLE = '⁸ṙ"+ƝZ+ƝµḊ_,IŒċP€µ⁹×þ6÷11ÆSḋþµ⁺Zµ“'
SUFFIX = "‘*þ⁵ÆSḋFM’"


def decode(raw):
    return "".join(jelly.code_page[i] for i in raw)


def unpack(path):
    raw = path.read_bytes()
    if len(raw) >= 150:
        raise ValueError("Entry exceeds 149 bytes")
    source = decode(raw)
    head, tail = source.split(MIDDLE)
    divisor = {PREFIX + "ȷ6": None, PREFIX + "FS$:38": 38}[head]
    weights = tail.removesuffix(SUFFIX)
    if not tail.endswith(SUFFIX) or len(weights) > 108:
        raise ValueError("Unrecognized Jelly expression")
    codes = np.array([jelly.code_page.index(c) for c in weights])
    if np.any(codes >= 250):
        raise ValueError("Invalid numeric literal")
    return source, divisor, codes


def sine_weights():
    # Use exact integer powers up to the call to sin, as in Jelly.
    return np.array([[math.sin(i**k) for k in range(1, 11)] for i in range(250)])


def features(images, divisor):
    x = images.astype(np.int64)
    axis = np.arange(-14, 15)
    moment = axis[:28] @ x @ axis[:28]
    denominator = 1000000 if divisor is None else divisor * x.sum((1, 2))[:, None]
    shifts = moment[:, None] * axis // denominator
    rows = np.take_along_axis(x, (np.arange(28) + shifts[:, :28, None]) % 28, axis=2)
    # Jelly pairs a 29-element shift vector with 28 rows and retains the tail.
    t = np.concatenate(
        (rows[:, :-1] + rows[:, 1:], rows[:, -1:] + shifts[:, -1:, None]), axis=1
    ).transpose(0, 2, 1)
    t = t[:, :-1] + t[:, 1:]
    gx = np.concatenate((np.diff(t, axis=1), t[:, -1:]), axis=1)
    gy = np.diff(t, axis=2)
    cross = np.concatenate((gx[:, :, :-1] * gy, gx[:, :, -1:]), axis=2)
    maps = np.stack((gx * gx, cross, np.pad(gy * gy, ((0, 0), (0, 0), (0, 1)))), axis=1)
    basis = np.sin(np.arange(1, 7)[:, None] * np.arange(1, 29) / 11)
    z = basis[:, :27] @ maps @ basis.T
    return z.transpose(0, 2, 1, 3).reshape(len(images), 108)


def batched(x, divisor):
    return np.concatenate(
        [features(x[i : i + 250], divisor) for i in range(0, len(x), 250)]
    )


def interpret(task):
    source, images = task
    program = jelly.parse_code(source)[-1]
    predictions = []
    for image in images:
        (digit,) = jelly.variadic_chain(program, [image.tolist()])
        predictions.append(digit)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the original interpreter on every image",
    )
    parser.add_argument("--qmnist", action="store_true", help="Use the extra 50k only")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    x, y = qmnist50k() if args.qmnist else mnist("test")
    n = len(y) if args.full else 64
    print(
        "QMNIST extra" if args.qmnist else "MNIST test",
        len(y),
        "Python",
        sys.version.split()[0],
        "NumPy",
        np.__version__,
        flush=True,
    )
    hits = []
    for path in (BASE, ENTRY):
        source, divisor, codes = unpack(path)
        scores = batched(x, divisor)[:, : len(codes)] @ sine_weights()[codes]
        pred = scores.argmax(1)
        tasks = [(source, x[i : min(i + 100, n)]) for i in range(0, n, 100)]
        if args.full:
            with multiprocessing.Pool(args.jobs) as pool:
                actual = np.concatenate(pool.map(interpret, tasks, chunksize=1))
        else:
            actual = interpret(tasks[0])
        np.testing.assert_array_equal(pred[:n], actual)
        ok = pred == y
        hits.append(ok)
        print(
            path.name,
            path.stat().st_size,
            "bytes",
            f"{ok.sum()}/{len(y)}",
            f"{ok.mean():.3%}",
            f"Jelly matched {n}/{n}",
            flush=True,
        )
    old, new = hits
    print(
        "fixed",
        sum(new & ~old),
        "lost",
        sum(old & ~new),
        "net",
        int(new.sum()) - int(old.sum()),
    )


if __name__ == "__main__":
    main()
