"""Evaluate trusted local entries one image at a time, without a training set."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import numpy as np

home = Path(__file__).resolve().parent
data = Path.home() / ".cache/mnist-golf/mnist.npz"
digest = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
if not data.exists():
    data.parent.mkdir(parents=True, exist_ok=True)
    with urlopen("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", timeout=60) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Invalid MNIST download")
    data.write_bytes(raw)
if sha256(data.read_bytes()).hexdigest() != digest:
    raise ValueError("Invalid cached data")
with np.load(data) as dataset:
    images, labels = dataset["x_test"], dataset["y_test"]
assert images.shape == (10000, 28, 28) and labels.shape == (10000,)


def evaluate(name, source):
    assert len(source) < 150
    code = compile(source, name, "exec")
    preds = []
    for x in images:
        scope = {"X": x}
        exec(code, scope)
        preds.append(scope["p"])
    preds = np.array(preds)
    correct = (preds == labels).sum()
    print(f"{name:14s} {len(source)} bytes   {correct}/10000   {correct/10000:.2%}", flush=True)
    return preds


ref = evaluate("m149.py", (home / "m149.py").read_bytes())
try:
    import pylab
except ImportError:
    print("Install matplotlib to include PyLab entries.")
else:
    for name in ("m145.py", "m146.py"):
        np.testing.assert_array_equal(ref, evaluate(name, (home / name).read_bytes()))
    best = evaluate("m147.py", (home / "m147.py").read_bytes())
    # AjanRaj, https://x.com/ajanraj25/status/2137349217542668606
    baseline = (home / "m145.py").read_bytes().replace(b" u\x07(", b" u@(").replace(b"+X)", b")")
    original = evaluate("AjanRaj", baseline)
    ref = best
    print(f"m147 vs AjanRaj. Fixed {sum((original != labels) & (ref == labels))}, lost {sum((original == labels) & (ref != labels))}")
