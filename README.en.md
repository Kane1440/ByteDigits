# ByteDigits

[中文](README.md) · [Training and controls](EXPERIMENTS.md) · [Sources](SOURCES.md)

**Diagonal82 recognizes handwritten digits in 82 bytes.** It takes one 28 × 28 grayscale image. Image processing, decoding and scoring take 43 bytes. The remaining 39 bytes store all the weights.

| Program | Size | MNIST test | QMNIST extra 50k |
|---|---:|---:|---:|
| [Diagonal82](entries/diagonal82.jelly) · Current | **82 bytes** | 95.00% | 94.324% |
| [j147](entries/j147.jelly) · Previous best | 147 bytes | **97.54%** | **97.094%** |

## Reading a stroke with two diagonals

The two sides of a stroke have opposite brightness gradients. Diagonal82 measures both diagonal differences in a 2 × 2 cell, combines them into a complex number and squares it. Opposite edges then reinforce each other. After low-frequency projection, each digit needs just 31 binary weights.

Training starts from random weights and reduces the number of bits in stages, optimizing all ten digits together at each stage. In a matched training run, estimating the fourth pixel from the other three cost 36 correct predictions on MNIST. [See the control](EXPERIMENTS.md#controls).

Across [15 MNIST-C corruptions](results/diagonal-mnist-c.txt), Diagonal82 scored **80.69%** on average. Accuracy ranged from 94.88% for brightness changes to 34.02% for translation. [Evaluation details](EXPERIMENTS.md#mnist-c)

## Verify

Run these commands from the repository root to print the current source and verify the two programs. The first evaluation downloads and checks the data.

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --source
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --size 147 --full
```

The original Jelly interpreter checked all 10,000 MNIST test predictions per program. NumPy scored QMNIST, with the first 64 predictions per program checked in Jelly. Sizes include code and weights in Jelly's single-byte code page. Training uses only MNIST training data. We inspected public test scores during development.

[Diagonal82 results](results/diagonal.txt) · [Training code](research/train_diagonal.py) · [j147 results](results/j147.txt) · [j147 demo](promo/media/ByteDigits-EN-loop.gif)
