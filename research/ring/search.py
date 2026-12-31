"""Fit a 26 by 10 binary matrix using continuous initialization and discrete search."""

from ctypes import c_int as I, c_float as R, c_void_p as P
from pathlib import Path
import time

import numpy as np

from research.ring.optimization import compile_kernel, metric, recalc


def norm(f):
    return np.ascontiguousarray(f / np.linalg.norm(f, axis=1, keepdims=True), dtype="f")


def init(f, y, seed, reg, runs=16, nb=1250, steps=450, v=9):
    """Relax bits to [0, 1], then gradually penalize fractional values."""
    rng = np.random.default_rng(seed)
    d = f.shape[1]
    f = norm(f)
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
    return (w > 0.5).astype("f")


def quench(g, h, w, rng, k, steps, tm, smooth, scale):
    """Anneal a regularized local quadratic in class-major order."""
    d = w.size
    s = w.T.ravel().astype("f")
    r = g.T.ravel().astype("f")
    m = h.transpose(1, 0, 3, 2).reshape(d, d).copy()
    a = np.linalg.inv(np.eye(d, dtype="f") + m / smooth)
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
    return z[sel].reshape(len(sel), 10, w.shape[0]).transpose(0, 2, 1)


def assess(x, y, w, idx):
    q = x @ w
    a = q[idx, y]
    q[idx, y] = -100.0
    m = a - q.max(1)
    return np.array(
        [(m > 0).mean(), *(0.5 * (1 + np.tanh(m * u)).mean() for u in (18, 7, 4))]
    )


def optimize(f, y, seed, steps, k=26):
    """Recombine candidate rows and columns and rescore proposals on all fit images."""
    start = time.time()
    rng = np.random.default_rng(seed)
    d = f.shape[1]
    f = norm(f)
    idx = np.arange(len(y))
    pool = {}
    seen = set()

    def enter(w):
        w = np.ascontiguousarray(w, dtype="f")
        key = w.tobytes()
        if key in seen:
            return
        seen.add(key)
        pool[key] = (assess(f, y, w, idx), w)

    # Keep the three initialization schedules and the first cohort's fixed bit
    # from the selected training run. All positions are encoded in the program.
    for rep, penalty in enumerate([0.006, 0.012, 0.023]):
        for w in init(f, y, seed + rep * 73, penalty):
            if rep == 0:
                w[1, 0] = 0
            enter(w)
    primary = np.array([0.014, 0.044, 0.20, 0.60])
    final = np.array([0.19, 0.16, 0.40, 0.25])
    for i in range(steps + 1):
        if i % 7 == 0 or i == steps:
            stack = list(pool.values())
            scores = np.stack([r[0] for r in stack])
            prog = min(1, i / (0.7 * steps))
            order = (scores @ (primary * (1 - prog) + final * prog)).argsort()[::-1]
            if i % 210 == 0 or i == steps:
                print(
                    "bits",
                    10 * d,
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
                return stack[order[0]][1]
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
        if rn < 0.31:
            # Recombine decisions for a whole feature across all ten classes.
            b = stack[order[int(rng.random() ** 1.4 * len(order))]][1]
            take = rng.random(d) < rng.uniform(0.10, 0.50)
            w[take] = b[take]
        elif rn < 0.54:
            b = stack[rng.integers(len(stack))][1]
            take = rng.random(10) < rng.uniform(0.12, 0.55)
            w[:, take] = b[:, take]
        elif rn < 0.89:
            for _ in range(rng.integers(1, 9)):
                j, c = rng.integers(d), rng.integers(10)
                if j + c:
                    w[j, c] = 1 - w[j, c]
        # Estimate moves cheaply, then score shortlisted proposals on the whole fit split.
        live = rng.integers(len(y), size=rng.integers(3800, 8500))
        x = f[live]
        lab = y[live]
        upper = 12 + 4 * prog
        v = rng.uniform(7, upper)
        hard = rng.uniform(0.05, 0.13 + 0.12 * prog)
        g, H = recalc(x, lab, w, v, hard)
        g /= len(lab)
        H /= len(lab)
        lam = 0.002 * 28 ** rng.uniform()
        cand = quench(
            g,
            H,
            w,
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


def init_kernel():
    global qfn
    qfn = compile_kernel(
        Path(__file__).with_name("quench.cpp"),
        "quench",
        [I, I, I, I, P, P, P, P, R, P, P],
    )
