"""Re-run the training-only distillation experiment. No test scores are read."""

import os
from base64 import b85decode
import heapq
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import time
import ctypes as ct
from ctypes import c_int as I, c_float as R, c_void_p as P

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ROOT, mnist

HERE = ROOT / "research"
# Fixed training-only teacher. See SOURCES.md for the sine-weight model.
teacher_codes = "p67dJM<cH3US1`7Hnp;mE0^|M$U<NXIFfWc7PYlsH9uV@CNtaRdi_?k=$|q0Td~kRd7*3Vb+jtmm+DlHNXLa)lZJTs0Oqh@WTx91KmuB+NLo)|L(>iwAnGgR^%_o}KO3fqd-|g}5VerP-fqGA6ZBvf_$N*{pVSl<?{JrLCDhC6%?&968k(-!7+WW-{k{t(>OWu=OY3gjoQhzmhJf=JYyOLS4Ac~8`x|tQ;p^cGmrh+%{f&@3F&xbluNpJH"
b = np.array(list(b85decode(teacher_codes)))
W = np.sin(b[:, None] ** np.arange(1.0, 11)).reshape(5, 5, 8, 10).transpose(1, 0, 2, 3)


def teach(x):
    n = len(x)
    r = np.arange(-14, 14)
    tau = (r @ x @ r) / x.sum((1, 2)) / 34
    j = np.clip(np.arange(28) + r[None, :, None] * tau[:, None, None], 0, 27)
    d = j.astype(int)
    p = np.arange(n)[:, None, None]
    i = np.arange(28)[None, :, None]
    T = x[p, i, d] * (1 - j + d) + x[p, i, np.minimum(d + 1, 27)] * (j - d)
    a, b = np.gradient(T, axis=(1, 2))
    S = np.sin(np.arange(1, 6)[:, None] * np.arange(28) / 10)
    g = np.stack([b * b, b * a, a * a], 1)
    L = S @ np.concatenate((g, g / 5, 15 * b[:, None], 15 * a[:, None]), axis=1) @ S.T
    return L.transpose(0, 2, 3, 1).reshape(n, 200) @ W.reshape(200, 10)


def fft(c, h=6, w=6):
    # irfftn of non-batch axes
    z = np.fft.ifftn(c, axes=tuple(range(1, c.ndim - 1)))[..., :w, :]
    return (
        np.fft.irfft(z, axis=-1)[..., :h]
        .transpose(0, *range(c.ndim - 1, 0, -1))
        .reshape(len(c), h, w, -1)
    )


def features(a, x):
    t = x.astype("f") ** a
    g = np.stack(np.gradient(t, axis=(1, 2)), 1)
    h = np.stack(np.gradient(g, axis=(1, 2, 3)), 1)
    return fft(x[:, None, None] * h, 3, 3).reshape(len(t), 54)


def norm(F):
    f = F.reshape(len(F), -1).astype("f")
    return np.ascontiguousarray(
        f / np.maximum(0.000001, np.sqrt(np.mean(f**2, 1, keepdims=True)))
    )


def makebook(power=11, sign=-1):
    C = (np.arange(128)[:, None] ** np.arange(power, power + 10)).astype("f") * (
        sign / 2.0**63
    )
    return np.ascontiguousarray(C - C.mean(1, keepdims=True), dtype="f")


def encode(s):
    return np.array(list(s.encode()), dtype="i")


def decode(a):
    return bytes(a.tolist()).decode()


C = makebook()
baseline = (ROOT / "baselines/ajanraj143.py").read_bytes().split(b'"')[1]
a = encode(baseline.decode())
codes = np.array([j for j in range(7, 128) if j not in [10, 13, 34, 92]])


def get():
    # Checkpoints from earlier local searches, in deterministic order.
    return [
        encode(bytes.fromhex(row).decode())
        for row in (HERE / "starts.hex").read_text().splitlines()
    ]


def compile_kernel(tmp):
    lib = Path(tmp) / "sweep.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-fPIC",
            "-shared",
            str(HERE / "sweep.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    cycle = ct.CDLL(str(lib)).sweep
    cycle.argtypes = [I, I, I, I, P, P, P, P, R, I, R, R, P, P]
    cycle.restype = None
    return cycle


def batch(C, G, H, u, T, ns, num, decay, rng, noise=1.0, codes=codes):
    c = np.ascontiguousarray(C[codes], dtype="f")
    a = np.array([np.where(codes == i)[0][0] for i in u], dtype="i")
    G = np.ascontiguousarray(G, dtype="f")
    H = np.ascontiguousarray(H, dtype="f")
    A = np.zeros((num, len(a)), dtype="i")
    E = np.zeros(num, "f")
    cycle(
        int(rng.integers(2**30)),
        len(u),
        len(c),
        num,
        a.ctypes.data,
        c.ctypes.data,
        G.ctypes.data,
        H.ctypes.data,
        T,
        ns,
        decay,
        noise,
        A.ctypes.data,
        E.ctypes.data,
    )
    return codes[A], E


def smooth(G, H, lam):
    # minimize over continuous small deviations in weights
    b = len(G) * 10
    h = H.reshape(b, b)
    mat = np.eye(b, dtype="f") + h / lam
    w = np.linalg.inv(mat)
    return (w @ G.ravel()).reshape(G.shape), (w @ h).reshape(H.shape)


def soft(q, t):
    e = np.exp((q - q.max(1, keepdims=True)) / t)
    return e / e.sum(1, keepdims=True)


def optim(f, label, teacher, seed=81, steps=290):
    rng = np.random.default_rng(seed)
    # blend ground truth with the teacher
    goal = 0.6 * np.eye(10, dtype="f")[label] + 0.4 * soft(teacher, 0.21)
    k = len(label)
    # compress easy cases when ranking
    q = f @ C[a]
    err = q.max(1) - q[np.arange(k), label]
    margin = np.partition(q, -2, axis=1)[:, -2] - q.max(1)
    ix = (margin > -1.12) | (err > 0)
    f0, g0, l0 = f[ix], goal[ix], label[ix]

    def evaluate0(u):
        p = soft(f0 @ C[u], 0.285)
        value = np.sum(p * g0, axis=1)
        return np.mean(value**0.31) + 0.155 * (p.argmax(1) == l0).mean()

    ranks = {}

    def add(b):
        key = decode(b)
        if key in ranks:
            return
        ranks[key] = evaluate0(b)

    for b in get():
        if np.isin(b, codes).all():
            add(b)
    st = time.time()
    best = -1
    for step in range(steps):
        pool = heapq.nlargest(70, ranks, key=ranks.get)
        u = encode(pool[min(len(pool) - 1, int(rng.exponential(10)))])
        T = 10 ** rng.uniform(-4.1, -2.52)
        ids = rng.integers(k, size=4600)
        z = f[ids]
        sc = rng.uniform(0.23, 0.59)
        p = soft(z @ C[u], sc)
        g0t = goal[ids]
        w = 0.24 + 0.76 * np.sum(p * g0t, axis=1) ** 0.37
        g = z.T @ ((p - g0t) * w[:, None]) * sc / len(z)
        h = np.empty((54, 10, 54, 10), "f")
        for i in range(10):
            for j in range(i + 1):
                h[:, j, :, i] = h[:, i, :, j] = (
                    z.T
                    @ (z * (w * p[:, i] * (float(i == j) - p[:, j]))[:, None])
                    / len(z)
                )
        g, h = smooth(g, h, 10 ** rng.uniform(-1.16, 0.72))
        Z, E = batch(
            C, g, h * rng.uniform(0.68, 1.24), u, T, 16, 24, 0.73, rng, noise=1.2
        )
        for b in Z[E.argsort()[:10]]:
            add(b)
        for i in range(9):
            v = encode(rng.choice(pool))
            t = np.where(rng.random(54) < 0.48, v, u)
            add(t)
            gg = g + (h.reshape(540, 540) @ (C[t] - C[u]).ravel()).reshape(54, 10)
            z2, _ = batch(C, gg, h, t, 0, 4, 1, 0.6, rng)
            add(z2[0])
        if step % 10 == 0:
            b = max(ranks, key=ranks.get)
            if ranks[b] > best:
                best = ranks[b]
                print(
                    step,
                    len(ranks),
                    round(time.time() - st, 2),
                    best,
                    np.sum((f @ C[encode(b)]).argmax(1) == label),
                    b.encode().hex(),
                    flush=True,
                )
    return max(ranks, key=ranks.get)


def main():
    global cycle
    x, y = mnist("train")
    batches = np.split(x[:50000], 250)
    f = norm(np.concatenate([features(0.81, t) for t in batches]))
    q = np.concatenate([teach(t) for t in batches])
    q = q / q.std(1, keepdims=True)
    q -= q.max(1, keepdims=True)
    print("step candidates seconds objective correct weight_hex", flush=True)
    with TemporaryDirectory() as tmp:
        cycle = compile_kernel(tmp)
        w = optim(f, y[:50000], q.astype("f")).encode()
    print("Final weights", w.hex())
    for name in ("d143", "d147"):
        src = (ROOT / "entries" / f"{name}.py").read_bytes()
        print(name, "matches saved weights", src.split(b'"')[1] == w)


if __name__ == "__main__":
    main()
