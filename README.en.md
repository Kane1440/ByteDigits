# ByteDigits · Ring46

[中文](README.md) · [46-byte program](research/ring/ring46.r4) · [Method and experiments](research/ring/README.en.md) · [Instruction set](research/ring/RASTER4.md) · [Scores](research/ring/scores.txt)

**Represent each image with 26 numbers. Classify it with 260 switches.** Ring46 gets **9,574 of 10,000** MNIST test images right, for **95.74%** accuracy.

<p align="center"><img width="840" src="research/ring/Ring46-EN.gif" alt="Eight neighbors around a stroke, two contrast maps and a switch that changes the prediction from 9 to 8"></p>

## Why does this 8 look like a 9?

At the marked point, the pixels to the left and right sum to 508. The pixels above and below sum to 13. Their difference, **+495**, is evidence for a horizontal stroke. Comparing the two diagonals gives a second signed number.

Multiply each difference by the center intensity and pool the results at 13 positions after correcting for the digit's location, slant and size. Each digit has 26 switches that select which values to add. **The 8 score includes the bottom-middle horizontal contrast. The 9 score skips it.** Omit this one feature and the model reads the image as a 9. On 10,000 validation images the same change costs 285 net correct predictions. [See the controls](research/ring/controls.txt).

## What fits in 46 bytes?

| Component | Size |
|---|---:|
| 10 digits × 26 switches | 260 bits |
| Instructions and operands | 104 bits |
| Alignment | 4 bits |
| **Program** | **368 bits / 46 bytes** |

[Raster4](research/ring/RASTER4.md) is a small language for two-dimensional arrays designed for this experiment. The 46 bytes include all weights and inference instructions. The [interpreter](research/ring/raster.py) adds **4,580 bytes**, bringing the two files to 4,626 bytes before Python and NumPy. The [benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench#rules) counts program bytes. New languages require manual review.

## Reproduce

| Dataset | Correct locally | Accuracy |
|---|---:|---:|
| MNIST test | 9,574 / 10,000 | 95.74% |
| QMNIST extra | 47,674 / 50,000 | 95.348% |
| One pixel in four directions | 38,296 / 40,000 | 95.74% |
| MNIST-C, 15 corruptions | 113,845 / 150,000 | 75.90% |

Run these commands from the repository root. The first runs offline tests. The second downloads and checks MNIST and QMNIST on first use. It runs the bytecode on each image and checks the prediction against an independent implementation using pixel sums.

```sh
uv run --python 3.12 --with-requirements requirements.txt python -m unittest research.ring.test_ring
uv run --python 3.12 --with-requirements requirements.txt python -m research.ring.verify --extra
```

[Training, MNIST-C and animation commands](research/ring/README.en.md#reproduce) · [Sources and credits](SOURCES.md) · [Previous main branch](https://github.com/Kane1440/ByteDigits/tree/archive/diagonal81)
