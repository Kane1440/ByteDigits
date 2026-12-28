"""Pinned datasets for the classifiers. Files stay outside the repository."""
import gzip
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "mnist-golf"
KERAS = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
QMNIST = "https://raw.githubusercontent.com/facebookresearch/qmnist/main/"


def fetch(url, digest):
    path = CACHE / url.rsplit("/", 1)[1]
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def mnist(split):
    raw = fetch(KERAS + "mnist.npz",
                "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1")
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        return d["x_" + split], d["y_" + split]


def qmnist50k():
    images = fetch(QMNIST + "qmnist-test-images-idx3-ubyte.gz",
                   "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375")
    labels = fetch(QMNIST + "qmnist-test-labels-idx1-ubyte.gz",
                   "3f384004f51536c2a29f2ce4d36388ee6cb8fff45bc3ad0cc588a86f2cc76375")
    # The first 10,000 reconstruct MNIST test. Skip them.
    x = np.frombuffer(gzip.decompress(images), np.uint8, offset=16)
    y = np.frombuffer(gzip.decompress(labels), np.uint8, offset=8)
    return x.reshape(60000, 28, 28)[10000:], y.reshape(60000)[10000:]
