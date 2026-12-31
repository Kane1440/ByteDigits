# ByteDigits

[中文](README.md) · [Training and controls](EXPERIMENTS.md) · [Sources](SOURCES.md)

## Ring46 · Why does the bottom stroke turn a 9 into an 8?

[Ring46](research/ring/README.en.md) compares two pairs of stroke directions at 13 positions. Each digit gets just 26 switches. It correctly identifies **9,574 of 10,000** MNIST test images and **47,674 of 50,000** additional QMNIST images.

The [program](research/ring/ring46.r4) takes **46 bytes** including every weight. The custom [Raster4 interpreter](research/ring/raster.py) adds **4,580 bytes**. These results were measured locally.

<p align="center"><img width="820" src="research/ring/Ring46-EN.gif" alt="The bottom horizontal contrast changes an MNIST prediction from 9 to 8"></p>

[Method and reproduction](research/ring/README.en.md) · [Instruction reference](research/ring/RASTER4.md) · [Verification log](research/ring/scores.txt)

## Jelly programs

**Diagonal81 recognizes handwritten digits in 81 bytes.** It takes one 28 × 28 grayscale image. Image processing, decoding and scoring take 43 bytes. The remaining 38 bytes store all the weights.

| Program | Size | MNIST test | QMNIST extra 50k |
|---|---:|---:|---:|
| [Diagonal81](entries/diagonal81.jelly) · Current | **81 bytes** | 95.10% | 94.246% |
| [j147](entries/j147.jelly) · Previous best | 147 bytes | **97.54%** | **97.094%** |

[All animations and rendering instructions](promo/README.md)

## Reading a stroke with two diagonals

The two sides of a stroke have opposite brightness gradients. Diagonal81 measures both diagonal differences in a 2 × 2 cell, combines them into a complex number and squares it. Opposite edges then reinforce each other. After low-frequency projection, 302 binary weights score all ten digits.

Training explores two projection grids. We transfer matching frequency pairs from the larger grid to the smaller one, then recombine weights by feature and by digit. Inference uses only a 5 × 5 grid. [See training and controls](EXPERIMENTS.md#training).

Across [15 MNIST-C corruptions](results/diagonal-mnist-c.txt), Diagonal81 scored **81.10%** on average. Accuracy ranged from 94.38% for brightness changes to 41.53% for translation. [Evaluation details](EXPERIMENTS.md#mnist-c)

## Verify

Run these commands from the repository root to print the current source and verify the two programs. The first evaluation downloads and checks the data.

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --source
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --size 147 --full
```

The original Jelly interpreter checked all 10,000 MNIST test predictions per program. NumPy scored QMNIST, with the first 64 predictions per program checked in Jelly. Sizes include code and weights in Jelly's single-byte code page. Training uses only MNIST training data. We inspected public test scores during development.

[Diagonal81 results](results/diagonal.txt) · [Training code](research/train_diagonal.py) · [j147 results](results/j147.txt) · [j147 demo](promo/media/ByteDigits-EN-loop.gif)
