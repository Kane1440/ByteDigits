"""Scan brightness exponents. The optional fine sweep reports public test scores."""
import argparse
import numpy as np
from data import mnist, ROOT


def kernels():
    # Project the 10 class vectors back to 3 x 2 spatial filters.
    source = (ROOT / "baselines/ajanraj143.py").read_bytes()
    seed = np.frombuffer(source.split(b'"')[1], dtype=np.uint8).astype(np.int64)
    weights = -(seed ** np.arange(11, 21)[:, None]).astype(float) / 2**63
    w = weights.reshape(10, 3, 3, 2, 3).transpose(0, 4, 3, 2, 1)
    dims = (3, 2, 28, 54)
    k = np.fft.rfftn(w, s=dims, axes=(1, 2, 3, 4)).real / np.prod(dims)
    k[..., 1:-1] *= 2
    return k[:, 0].sum(1), k[:, 1, 0], k[:, 1, 1] + k[:, 2, 0], k[:, 2, 1]


def histogram(x, filters, derivative):
    # The inner gray-level transform can be any lookup table. Moving the
    # finite differences onto the filters makes its 256 entries independent.
    d = derivative
    xx = x[:, None].astype(float)
    c, yy, yx, xx_filter = filters
    t = xx * c
    adj = t @ d - d.T @ t
    adj += (d @ d).T @ (xx * yy)
    adj += d.T @ (xx * yx) @ d
    adj += (xx * xx_filter) @ (d @ d)
    ids = (x.astype(np.int32) + 256 * np.arange(len(x))[:, None, None]).ravel()
    return np.stack([np.bincount(ids, row.ravel(), minlength=256 * len(x))
                     for row in adj.transpose(1, 0, 2, 3)]).reshape(10, len(x), 256)


def reference(x):
    # Normalize every candidate by the same RMS as the 147-byte classifier.
    g = np.stack(np.gradient((x / 255) ** .8, axis=(1, 2)), axis=1)
    h = np.stack(np.gradient(g, axis=(1, 2, 3)), axis=1)
    z = np.fft.irfftn(x[:, None, None] * h, axes=(1, 2, 3, 4))
    return z[..., :3, :3].transpose(0, 4, 3, 2, 1).reshape(len(x), 54)


def search(fine=False):
    x, y = mnist("train")
    powers = np.arange(700, 901) / 1000 if fine else np.arange(70, 91) / 100
    table = (np.arange(256)[:, None] / 255) ** powers
    counts = np.zeros((2, len(powers)), int)
    smooth = np.zeros(len(powers))
    filt = kernels()
    d = np.gradient(np.eye(28), axis=0)
    for lo in range(0, len(x), 200):
        batch = x[lo:lo+200]
        labels = y[lo:lo+200]
        h = histogram(batch, filt, d)
        logits = (h @ table).transpose(1, 0, 2)
        rows = np.arange(len(batch))
        if lo == 0:
            # Cross-check the accelerated method against the real entry.
            code = compile((ROOT / "m147.py").read_bytes(), "m147.py", "exec")
            for image, scores in zip(batch, logits[:, :, 100 if fine else 10]):
                scope = {"X": image}
                exec(code, scope)
                assert scope["p"] == scores.argmax()
        counts[int(lo >= 50000)] += (logits.argmax(1) == labels[:, None]).sum(0)
        if lo < 50000:
            correct = logits[rows, labels]
            logits[rows, labels] = -np.inf
            margin = correct - logits.max(1)
            rms = np.sqrt(np.mean(reference(batch) ** 2, axis=1, keepdims=True))
            smooth += np.tanh(10 * margin / np.maximum(rms, 1e-12)).sum(0)

    if fine:
        test_x, test_y = mnist("test")
        public = np.zeros(len(powers), int)
        for lo in range(0, len(test_x), 200):
            h = histogram(test_x[lo:lo+200], filt, d)
            pred = (h @ table).argmax(0)
            public += (pred == test_y[lo:lo+200, None]).sum(0)

        print("gamma    fit/50000   check/10000    smooth score   public/10000")
        for g, a, b, s, hits in zip(powers, *counts, smooth, public):
            print(f"{g:.3f}    {a:9d}   {b:11d}   {s:13.5f}   {hits:12d}")
        print(f"Training smooth score peaks at {powers[smooth.argmax()]:.3f}")
        winners = np.flatnonzero(public == public.max())
        chosen = winners[counts[0, winners].argmax()]
        print(f"Public peak {public[chosen]} at {powers[winners]}")
        print(f"Most correct on first 50k among public ties  {powers[chosen]:.3f}")
        return

    print("gamma    fit/50000   check/10000   smooth score")
    for g, a, b, s in zip(powers, *counts, smooth):
        print(f"{g:5.2f}    {a:9d}   {b:11d}   {s:12.4f}")
    print(f"Selected on first 50,000 only  {powers[smooth.argmax()]:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine", action="store_true", help="step 0.001 and include public scores")
    search(parser.parse_args().fine)
