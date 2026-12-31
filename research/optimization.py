"""Minibatch curvature and candidate scoring for discrete digit classifiers."""

import ctypes as ct
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np


def compile_kernel(source, function, types):
    with TemporaryDirectory() as path:
        lib = Path(path) / "kernel.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-ffast-math",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
        call = getattr(ct.CDLL(str(lib)), function)
        call.restype = None
        call.argtypes = types
        return call


def recalc(x, y, w, beta=10, hard=0):
    """Freeze confidence weights during this local quadratic approximation."""
    n, k = x.shape
    s = x @ w
    p = s - np.max(s, axis=1, keepdims=True)
    p *= beta
    np.exp(p, out=p)
    p /= p.sum(1, keepdims=True)
    wi = p[np.arange(n), y] ** hard
    r = p.copy()
    r[np.arange(n), y] -= 1
    g = x.T @ (r * wi[:, None])
    h = np.empty((k, 10, k, 10), dtype="f")
    for i in range(10):
        for j in range(i + 1):
            a = x.T @ (x * (beta * p[:, i] * ((i == j) - p[:, j]) * wi)[:, None])
            h[:, i, :, j] = a
            h[:, j, :, i] = a
    return g, h


def metric(x, y, w, v=10, eps=0.0):
    q = (x @ w) * v
    z = q - q.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    pt = z[..., np.arange(len(y)), y]
    return -np.log(pt).mean(axis=-1) if not eps else (1 - pt**eps).mean(axis=-1) / eps
