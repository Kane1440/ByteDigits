"""Train Diagonal81 from random weights. Only the final program is written."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int as I, c_float as R, c_void_p as P
from pathlib import Path
import sys
import time
import numpy as np

from diagonal import ROOT, features, layout, pack, program
from optimization import compile_kernel, metric, recalc

sys.path.insert(0, str(ROOT))
from data import mnist


def norm(f):
    return np.ascontiguousarray(f / np.linalg.norm(f, axis=1, keepdims=True), dtype="f")


def init(
    f, y, h, mask, seed=0, runs=8, nb=1500, steps=450, v=9, reg=0.02, *, pin_first=True
):
    """Relax bits to [0, 1], then gradually penalize fractional values."""
    rng = np.random.default_rng(seed)
    d = (h + 9) // 10
    m = mask.astype("f")
    f = norm(f[:, :d])
    w = rng.uniform(0.05, 0.95, (runs, d, 10)).astype("f")
    av = np.zeros_like(w)
    sq = np.zeros_like(w)
    target = np.eye(10, dtype="f")[y]
    temp = np.linspace(0.68, 1.14, runs, dtype="f")[:, None, None]
    for i in range(steps):
        t = i / steps
        j = rng.integers(len(y), size=nb)
        x = f[j]
        labels = target[j]
        w *= m
        if pin_first:
            w[:, 0, 0] = 1.0
        q = x @ (w * (temp * v))
        q -= q.max(axis=2, keepdims=True)
        np.exp(q, out=q)
        q /= q.sum(axis=2, keepdims=True)
        g = x.T @ (q - labels)
        g += (0.5 - w) * (reg * nb * (0.005 + t**3.2))
        av *= 0.78
        av += 0.22 * g
        sq *= 0.97
        sq += 0.03 * g * g
        w -= 0.032 * (1 - 0.72 * t) * av / np.sqrt(sq + 0.001)
        np.clip(w, 0, 1, out=w)
    return (w > 0.5).astype("f") * m


def quench(g, h, w, mask, rng, k=32, steps=32, tm=0.0002, smooth=0, scale=1):
    """Search only the representable coordinates. Dampen curvature before annealing."""
    ix = np.flatnonzero(mask.T.ravel())
    d = len(ix)
    s = w.T.ravel()[ix].astype("f")
    r = g.T.ravel()[ix].astype("f")
    m = h.transpose(1, 0, 3, 2).reshape(w.size, w.size)[ix, :][:, ix].copy()
    if smooth:
        mat = np.eye(d, dtype="f") + m / smooth
        a = np.linalg.inv(mat)
        r = a @ r
        m = a @ m
    m = np.ascontiguousarray(m * scale, dtype="f")
    temp = (tm * 2 ** rng.uniform(-2, 2, k)).astype("f")
    z = np.empty((k, d), "f")
    loss = np.empty(k, "f")
    qfn(
        d,
        k,
        steps,
        int(rng.integers(2**30)),
        s.ctypes.data,
        r.ctypes.data,
        m.ctypes.data,
        temp.ctypes.data,
        0.003 ** (1 / steps),
        z.ctypes.data,
        loss.ctypes.data,
    )
    sel = np.unique(z, axis=0, return_index=True)[1]
    sel = sel[loss[sel].argsort()]
    t = np.zeros((len(sel), 10, w.shape[0]), "f")
    t.reshape(len(sel), -1)[:, ix] = z[sel]
    return t.transpose(0, 2, 1)


def assess(x, y, w, idx):
    q = x @ w
    a = q[idx, y]
    q[idx, y] = -100.0
    m = a - q.max(1)
    return np.array(
        [(m > 0).mean(), *(0.5 * (1 + np.tanh(m * u)).mean() for u in (18, 7, 4))]
    )


def optimize(
    f,
    y,
    h,
    seed,
    steps,
    parents=None,
    *,
    k=26,
    tail=False,
    focus="initial",
    raw_bits=False,
):
    start = time.time()
    rng = np.random.default_rng(seed)
    d = (h + 9) // 10
    # A final short row and a balanced split are two distinct layouts.
    mask = np.arange(d)[:, None] + np.arange(10) * d < h if tail else layout(h)
    merge_rows = focus != "initial"
    margin = focus == "margin"
    packlen = round(h / np.log2(250))
    f = norm(f[:, :d])
    idx = np.arange(len(y))
    pool = {}
    seen = set()

    def enter(w):
        w = np.ascontiguousarray(w, dtype="f") * mask
        key = w.tobytes()
        if key in seen:
            return
        seen.add(key)
        # A raw matrix has no leading sentinel or forbidden literal bytes.
        if not raw_bits:
            bits = pack(w, mask)
            if len(bits) > packlen or 127 in bits or w[0, 0] != 1:
                return
        pool[key] = (assess(f, y, w, idx), w)

    if parents is None:
        for rep, penalty in enumerate([0.006, 0.012, 0.023]):
            raw = init(
                f,
                y,
                h,
                mask,
                seed + rep * 73,
                runs=16,
                nb=1250,
                steps=450,
                reg=penalty,
                pin_first=not raw_bits,
            )
            for w in raw:
                if rep == 0:
                    w[1, 0] = 0
                enter(w)
    else:
        # Reuse the full bank of heads, keeping the low-frequency prefix per class.
        for w in parents:
            if len(w) < d:
                w = np.pad(w, ((0, d - len(w)), (0, 0)))
            enter(w[:d])
    if not pool:
        raise ValueError(h)
    primary = np.array([0.18, 0.11, 0.42, 0.29])
    final = np.array([0.52, 0.21, 0.22, 0.05])
    if margin:
        primary = np.array([0.014, 0.044, 0.20, 0.60])
        final = np.array([0.19, 0.16, 0.40, 0.25])
    elif focus == "hits":
        final = np.array([0.63, 0.23, 0.10, 0.04])
    for i in range(steps + 1):
        if i % 7 == 0 or i == steps:
            stack = list(pool.values())
            scores = np.stack([r[0] for r in stack])
            prog = min(1, i / (0.7 * steps))
            order = (scores @ (primary * (1 - prog) + final * prog)).argsort()[::-1]
            if i % 210 == 0 or i == steps:
                print(
                    "bits",
                    h,
                    "round",
                    i,
                    "candidates",
                    len(seen),
                    "train correct",
                    round(scores[order[0], 0] * len(y)),
                    "seconds",
                    round(time.time() - start, 1),
                    flush=True,
                )
            if i == steps:
                return np.stack([stack[j][1] for j in order[:k]])
            # Keep specialists for each margin scale in addition to the overall leaders.
            sel = set(order[:k])
            for j in range(4):
                sel.update(scores[:, j].argsort()[-4:])
            pool = {stack[j][1].tobytes(): stack[j] for j in sel}
            stack = list(pool.values())
            scores = np.stack([r[0] for r in stack])
        u = rng.dirichlet(
            [0.18 + 1.3 * prog, 0.19 + 0.4 * prog, 1.1 - 0.5 * prog, 0.65 - 0.38 * prog]
        )
        order = (scores @ u).argsort()[::-1]
        w = stack[order[int(rng.random() ** 2.35 * len(order))]][1].copy()
        rn = rng.random()
        if merge_rows and rn < 0.31:
            # Recombine decisions for a whole feature across all ten classes.
            b = stack[order[int(rng.random() ** 1.4 * len(order))]][1]
            take = rng.random(d) < rng.uniform(0.10, 0.50)
            w[take] = b[take]
        elif rn < (0.54 if merge_rows else 0.43):
            b = stack[rng.integers(len(stack))][1]
            take = rng.random(10) < rng.uniform(0.12, 0.55)
            w[:, take] = b[:, take]
        elif rn < (0.89 if merge_rows else 0.72):
            for _ in range(rng.integers(1, 9)):
                j, c = rng.integers(d), rng.integers(10)
                if j + c and mask[j, c]:
                    w[j, c] = 1 - w[j, c]
        # Estimate moves cheaply, then score shortlisted proposals on all 60k.
        live = rng.integers(len(y), size=rng.integers(3800, 8500))
        x = f[live]
        lab = y[live]
        upper = 12 + (4 if margin else 9) * prog
        v = rng.uniform(7, 16 + 14 * prog if focus == "hits" else upper)
        hard = rng.uniform(0.05, 0.13 + 0.12 * prog if margin else 0.29 + 0.46 * prog)
        g, H = recalc(x, lab, w, v, hard)
        g /= len(lab)
        H /= len(lab)
        lam = 0.002 * 28 ** rng.uniform()
        cand = quench(
            g,
            H,
            w,
            mask,
            rng,
            k=36,
            steps=40,
            tm=0.00046,
            smooth=lam,
            scale=rng.uniform(0.55, 1.14),
        )
        cand = [c for c in cand if c.tobytes() not in seen]
        if not cand:
            continue
        quality = metric(x[:2300], lab[:2300], np.stack(cand[:14]), v=13, eps=0.36)
        for j in quality.argsort()[:4]:
            enter(cand[j])


BITS = 302


def crop_weights(population):
    # Preserve matching frequency pairs when transferring from a 6x6 grid.
    padded = np.zeros((len(population), 72, 10), dtype="f")
    padded[:, : population.shape[1]] = population
    pairs = padded.reshape(len(population), 6, 6, 2, 10)
    return pairs[:, :5, :5].reshape(len(population), 50, 10)


def train(six, y):
    """Learn on two frequency grids. Only the smaller grid is used at inference."""
    f = six.reshape(-1, 6, 6, 2)[:, :5, :5].reshape(len(y), 50)
    with ThreadPoolExecutor(max_workers=3) as pool:
        left = pool.submit(optimize, f, y, 303, 68, 1200)
        right = pool.submit(optimize, f, y, 295, 57, 975, tail=True)
        a = optimize(six, y, 342, 80, 840)
        b = optimize(six, y, 318, 29, 770, a)
        p = pool.submit(optimize, six, y, 302, 128, 1100, b)
        q = pool.submit(optimize, six, y, 295, 97, 925, b)
        c = optimize(six, y, 310, 18, 700, b)
        d = optimize(six, y, 303, 82, 1400, c)
        even, uneven = left.result(), right.result()
        banks = (a, b, c, d, p.result(), q.result())
        start = [w for bank in banks for w in crop_weights(bank)] + [*even, *uneven]
        future = pool.submit(
            optimize, f, y, 295, 61, 1400, start, tail=True, focus="hits"
        )
        stable = optimize(f, y, 302, 215, 1260, start, focus="margin")
        accurate = future.result()
    wide = optimize(
        f, y, 310, 58, 965, [*stable, *accurate, *even, *uneven], focus="margin"
    )
    return optimize(f, y, BITS, 617, 1010, wide, focus="margin")[0]


def init_kernel():
    global qfn
    qfn = compile_kernel(
        Path(__file__).with_name("quench.cpp"),
        "quench",
        [I, I, I, I, P, P, P, P, R, P, P],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "retrained")
    args = parser.parse_args()
    init_kernel()
    x, y = mnist("train")
    raw = program(train(features(x, width=6), y), BITS)
    if len(raw) != 81:
        raise ValueError(f"Expected an 81-byte program, got {len(raw)} bytes")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "diagonal81.jelly"
    path.write_bytes(raw)
    print(path, len(raw), "bytes")


if __name__ == "__main__":
    main()
