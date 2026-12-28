"""Reproduce the 90-code search before pruning and changing the deskew divisor."""

import tempfile
import numpy as np
import distill
from data import mnist
from verify_jelly import (
    BASE,
    ENTRY,
    PREFIX,
    MIDDLE,
    SUFFIX,
    batched,
    unpack,
    sine_weights,
    jelly,
)


def hessian(q, f, labels, temperature=0.4, reg=0.0, power=0.5):
    # Hessian shape d,c,d,c
    b, d = f.shape
    ri = np.arange(b)
    p = (q - q.max(1, keepdims=True)) / temperature
    np.exp(p, out=p)
    p /= p.sum(1, keepdims=True)
    w = 1 - reg + reg * p[ri, labels] ** power
    r = p.copy()
    r[ri, labels] -= 1
    g = f.T @ (w[:, None] * r) * temperature
    h = np.empty((d, 10, d, 10), "f")
    for k in range(10):
        for i in range(k + 1):
            A = f.T @ (f * ((float(k == i) - p[:, i]) * w * p[:, k])[:, None])
            h[:, k, :, i] = A
            h[:, i, :, k] = A
    return g / b, h / b


def rank(f, y, C, b):
    q = f @ C[b]
    q -= q.max(1, keepdims=True)
    p = np.exp(q / 0.55)
    confidence = p[np.arange(len(q)), y] / p.sum(1)
    return 0.22 * (q.argmax(1) == y).mean() + 0.78 * (confidence**0.34).mean()


def train(f, y, C, b):
    rng = np.random.default_rng(5)
    codes = np.arange(250)
    u = b.copy()
    best = rank(f, y, C, u)
    selected = u.copy()
    for i in range(38):
        progress = i / 38
        t = 0.72 * (1.09 - 0.38 * progress)
        q = f @ C[u]
        margin = q[np.arange(len(q)), y] - np.partition(q, -2, axis=1)[:, -2]
        ix = np.flatnonzero(margin < 5.4 * t)
        if len(ix) > 13500:
            ix = rng.choice(ix, size=13500, replace=False)
        g, h = hessian(q[ix], f[ix], y[ix], t, reg=0.6)
        g *= len(ix) / len(f)
        h *= len(ix) / len(f)
        g, h = distill.smooth(g, h, 0.12 * 150**progress)
        z, energy = distill.batch(
            C,
            g,
            h * rng.uniform(0.92, 1.33),
            u,
            0.00022 * (1 - progress) ** 2,
            9,
            9,
            0.68,
            rng,
            noise=1.7,
            codes=codes,
        )
        u = z[energy.argmin()]
        score = rank(f, y, C, u)
        if score > best:
            best, selected = score, u.copy()
            print(
                "step",
                i,
                "objective",
                round(float(best), 8),
                "changed codes",
                sum(u != b),
                flush=True,
            )
    return selected


def main():
    x, y = mnist("train")
    _, _, base = unpack(BASE)
    raw = batched(x[:50000], None).astype("f")
    f = distill.norm(raw[:, :90])
    W = sine_weights()
    C = np.ascontiguousarray(W - W.mean(1, keepdims=True), dtype="f")
    with tempfile.TemporaryDirectory() as tmp:
        distill.cycle = distill.compile_kernel(tmp)
        b = train(f, y[: len(f)], C, np.pad(base, (0, 90 - len(base))))
    # Both 0 and 1 generate class-independent scores. Drop only trailing codes.
    b = b[: np.flatnonzero(b > 1)[-1] + 1]
    # 38 was chosen in a separate exploratory comparison of deskew formulas.
    text = PREFIX + "FS$:38" + MIDDLE + "".join(jelly.code_page[v] for v in b) + SUFFIX
    result = bytes(map(jelly.code_page.index, text))
    print("Weight codes", len(b), "total bytes", len(result))
    print("Hex", result.hex())
    print("Matches saved entry", result == ENTRY.read_bytes())


if __name__ == "__main__":
    main()
