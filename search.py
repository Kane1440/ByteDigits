"""Repeat the brightness exponent search on the 60,000 training images."""
from pathlib import Path
import numpy as np

cache = Path.home() / ".cache/mnist-golf/mnist.npz"
if not cache.exists():
    raise SystemExit("Run verify.py first to cache MNIST.")
with np.load(cache) as data:
    x, y = data["x_train"], data["y_train"]

# Fixed weights from https://x.com/ajanraj25/status/2137349217542668606
source = Path(__file__).with_name("m147.py").read_bytes()
seed = source.split(b'"')[1]
weights = np.array(list(seed)) ** np.c_[11:21]


def predict(batch, exponent):
    # Exclude the batch axis from both gradients and from the Fourier transform.
    a = np.stack(np.gradient(batch ** exponent, axis=(1, 2)), axis=1)
    h = np.stack(np.gradient(a, axis=(1, 2, 3)), axis=1)
    z = batch[:, None, None] * h
    # Separable equivalent of irfftn, discarding unneeded rows before irfft.
    partial = np.fft.ifftn(z, axes=(1, 2, 3))[..., :3, :]
    top = np.fft.irfft(partial, axis=-1)[..., :3]
    features = top.transpose(0, 4, 3, 2, 1).reshape(len(batch), 54)
    return (features @ weights.T).argmin(axis=1)


for power in (1.0, .9, .8, .7):
    predictions = np.concatenate([predict(chunk, power) for chunk in np.split(x, 300)])
    print(f"power={power}  {sum(predictions == y)}/{len(y)}  {np.mean(predictions == y):.4%}", flush=True)
