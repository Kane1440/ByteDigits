"""Test the fourth corner with a matched, independently trained 310-bit control."""

from diagonal import ROOT, features, predict, unpack
from train_diagonal import init_kernel, train
from data import mnist, qmnist50k


def main():
    init_kernel()
    x, y = mnist("train")
    control = features(x, three_corners=True)
    three = train(control, y)
    four = unpack((ROOT / "entries/diagonal82.jelly").read_bytes())
    for split in ("train", "test", "extra"):
        if split != "train":
            x, y = mnist(split) if split == "test" else qmnist50k()
            control = features(x, three_corners=True)
        a = predict(control, three) == y
        b = predict(features(x), four) == y
        print(
            split,
            len(y),
            "three",
            int(a.sum()),
            "four",
            int(b.sum()),
            "fixed",
            int((~a & b).sum()),
            "lost",
            int((a & ~b).sum()),
        )


if __name__ == "__main__":
    main()
