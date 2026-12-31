"""How much information does each group carry for the frozen classifier?"""

from data import mnist
from research.ring import model


def main():
    images, labels = mnist("train")
    images, labels = images[50000:], labels[50000:]
    g = model.GEOMETRY
    w = g.unpack(model.ENTRY.read_bytes())
    f = g.features(images)
    base = (f @ w).argmax(1)
    correct = base == labels
    print("validation 10000, fixed weights, no refitting")
    print("case     correct   lost   gained   prediction_changes")

    def measure(case, features):
        pred = (features @ w).argmax(1)
        right = pred == labels
        print(
            f"{case:<12} {right.sum():4d}    {(correct & ~right).sum():4d}     {(right & ~correct).sum():4d}             {(base != pred).sum():4d}"
        )

    measure("full", f)
    for name, i in (
        ("no_axial", slice(0, 13)),
        ("no_diagonal", slice(13, None)),
        ("no_item_13", 12),
    ):
        partial = f.copy()
        partial[:, i] = 0
        measure(name, partial)
    measure("no_deskew", model.Geometry(g.omit, shear=0).features(images))


if __name__ == "__main__":
    main()
