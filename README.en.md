# MNIST under 150 bytes

[中文](README.md) · [Credits](SOURCES.md) · [Experiments](EXPERIMENTS.md)

**148 bytes including weights. 9,539 correct predictions on the 10,000-image MNIST test set.**

```python
from pylab import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@irfftn(X*d(d(X**.81))).T[:3,:3].flat)
```

Supply one 28 × 28 NumPy `uint8` image as `X`, with white ink on black and the original 0–255 range. The prediction is stored in `p`. Keep the leading space in the byte string. Byte counts include imports, weights and inference logic, with LF line endings and no final newline. They exclude the Python runtime, packages and evaluation harness.

| Entry | Bytes | MNIST | QMNIST extra 50k |
|---|---:|---:|---:|
| [AjanRaj](baselines/ajanraj143.py) | 143 | 95.31% | 94.472% |
| [m145](m145.py) | 145 | 95.34% | — |
| [m146](m146.py) | 146 | 95.34% | — |
| [m147](m147.py) | 147 | 95.38% | **94.528%** |
| [m148](m148.py) | 148 | **95.39%** | 94.518% |
| [m149](m149.py) | 149 | 95.34% | — |

The 147- and 148-byte entries reuse [AjanRaj’s weights](https://x.com/ajanraj25/status/2137349217542668606). Applying a fractional power before computing gradients gives faint strokes more weight relative to bright ones. The 148-byte entry changes the exponent from 0.8 to 0.81. It corrected four previous errors on MNIST and introduced three. It got five fewer digits right on the extra 50,000 QMNIST examples. Neither result establishes a reliable advantage on new data.

The 145-byte variant adjusts one weight byte and adds the input back before the inverse transform. The 146-byte version escapes the control character. The 149-byte version uses NumPy alone. These three entries give identical predictions on MNIST.

## Reproduce

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify.py
uv run --python 3.12 --with-requirements requirements.txt python verify.py --qmnist
uv run --python 3.12 --with-requirements requirements.txt python sweep.py
```

Alternatively, install `requirements.txt` and run `python verify.py`. Use `--numpy-only` to check just m149. The scripts download and verify the datasets and cache them under `~/.cache/mnist-golf`. See the [MNIST](results/mnist.txt), [QMNIST](results/qmnist.txt) and [sweep](results/sweep.txt) logs.

The MNIST test score has been viewed repeatedly during development. The extra QMNIST examples were evaluated after the candidates were fixed. [Sources and credits](SOURCES.md) cover the published classifiers by Miles Cranmer, Solstice and AjanRaj.
