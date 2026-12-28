"""Repeat the initial four-point sweep on the MNIST training split."""
import numpy as np
from data import ROOT, mnist


def predict(batch, exponent, weights):
    # Exclude the batch axis from both gradients and from the Fourier transform.
    a = np.stack(np.gradient(batch ** exponent, axis=(1, 2)), axis=1)
    h = np.stack(np.gradient(a, axis=(1, 2, 3)), axis=1)
    z = batch[:, None, None] * h
    # Separable equivalent of irfftn, discarding unneeded rows before irfft.
    partial = np.fft.ifftn(z, axes=(1, 2, 3))[..., :3, :]
    top = np.fft.irfft(partial, axis=-1)[..., :3]
    features = top.transpose(0, 4, 3, 2, 1).reshape(len(batch), 54)
    return (features @ weights.T).argmin(axis=1)


def search():
    x, y = mnist("train")
    src = (ROOT / "baselines/ajanraj143.py").read_bytes()
    seed = src.split(b'"')[1]
    weights = np.array(list(seed), dtype=np.int64) ** np.c_[11:21]
    for power in (1.0, .9, .8, .7):
        predictions = np.concatenate([predict(chunk, power, weights)
                                      for chunk in np.split(x, 300)])
        print(f"power={power}  {sum(predictions == y)}/{len(y)}  {np.mean(predictions == y):.4%}", flush=True)


if __name__ == "__main__":
    search()
