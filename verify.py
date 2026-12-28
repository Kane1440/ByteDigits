"""Evaluate trusted local classifiers one image at a time."""
import argparse
import sys
import numpy as np
from data import ROOT, mnist, qmnist50k


DISTILLED = ["entries/d143.py", "entries/d147.py"]
PUBLIC = ["baselines/ajanraj143.py", "m145.py", "m146.py",
          "m147.py", "m148.py", "m149.py", "entries/g149.py"] + DISTILLED
HOLDOUT = ["baselines/ajanraj143.py", "m147.py", "m148.py", "entries/g149.py"] + DISTILLED


def evaluate(path, images):
    src = path.read_bytes()
    if len(src) >= 150:
        raise ValueError(f"{path.name} exceeds the 149-byte limit")
    code = compile(src, path.name, "exec")
    predictions = []
    for image in images:
        scope = {"X": image}
        exec(code, scope)
        predictions.append(scope["p"])
    return np.array(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qmnist", action="store_true", help="use only the extra 50,000 digits")
    parser.add_argument("--numpy-only", action="store_true", help="run m149 without PyLab")
    args = parser.parse_args()
    entries = HOLDOUT if args.qmnist else PUBLIC
    print(f"Python {sys.version.split()[0]}  NumPy {np.__version__}", end="")
    if args.numpy_only:
        entries = ["m149.py"]
    else:
        import matplotlib
        print(f"  Matplotlib {matplotlib.__version__}", end="")
    print()
    x, y = qmnist50k() if args.qmnist else mnist("test")
    count = 50000 if args.qmnist else 10000
    if x.shape != (count, 28, 28) or y.shape != (count,):
        raise ValueError("Unexpected dataset size")
    print("QMNIST extra 50k" if args.qmnist else "MNIST test")
    results = {}
    for name in entries:
        path = ROOT / name
        pred = evaluate(path, x)
        results[name] = pred
        hits = np.count_nonzero(pred == y)
        print(f"{path.name:15s} {path.stat().st_size} bytes   {hits}/{count}   {hits/count:.3%}", flush=True)
    if "m145.py" in results:
        np.testing.assert_array_equal(results["m145.py"], results["m146.py"])
        np.testing.assert_array_equal(results["m145.py"], results["m149.py"])
    if "m148.py" in results:
        new = results["m148.py"] == y
        for name in ["baselines/ajanraj143.py", "m147.py", *DISTILLED]:
            old = results[name] == y
            print(f"m148 vs {name}   fixed {sum(new & ~old)}   lost {sum(old & ~new)}")
        best = results["entries/g149.py"] == y
        print(f"g149 vs m148.py   fixed {sum(best & ~new)}   lost {sum(new & ~best)}")
        for name, ref in zip(DISTILLED, ("baselines/ajanraj143.py", "m147.py")):
            new, old = results[name] == y, results[ref] == y
            print(f"{name} vs {ref}   fixed {sum(new & ~old)}   lost {sum(old & ~new)}")


if __name__ == "__main__":
    main()
