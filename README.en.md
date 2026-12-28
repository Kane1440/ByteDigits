# ByteDigits · MNIST under 150 bytes

[中文](README.md) · [Credits](SOURCES.md) · [Experiments](EXPERIMENTS.md)

<p align="center">
  <img src="promo/media/ByteDigits-EN-loop.gif" width="560" alt="Handwritten digits, 87 features, predictions and the complete 147-byte Jelly source">
</p>
<p align="center">
  <strong>Download the 20-second demo</strong> &nbsp; <a href="promo/media/ByteDigits-EN.mp4?raw=true">English MP4</a> &nbsp;·&nbsp; <a href="promo/media/ByteDigits-ZH.mp4?raw=true">中文 MP4</a>
</p>

## Jelly · 147 bytes · 97.54%

[The scored file](entries/j147.jelly) got **9,754 of 10,000** MNIST digits right. It uses 19 more bytes than [Solstice's 128-byte entry](https://x.com/SolsticeEm73365/status/2137422133123063925) and recognized 36 more digits. Both programs include all weights and take one raw 28 × 28 pixel matrix as input.

| Program | Bytes | [MNIST](results/jelly-mnist.txt) | [QMNIST extra 50k](results/jelly-qmnist.txt) |
|---|---:|---:|---:|
| [Solstice](baselines/solstice128.jelly) | 128 | 97.18% | 96.864% |
| [j147](entries/j147.jelly) | 147 | **97.54%** | **97.094%** |

The byte count uses Jelly's single-byte code page. The [UTF-8 rendering](entries/j147.utf8.txt) takes 271 bytes. We expanded the weight string from 72 to 87 codes and normalized the deskew correction by total image brightness. Public scores informed selection. See the [experiment notes](EXPERIMENTS.md) for training details.

Run these commands at the repository root. The full check compares every MNIST prediction with the original Jelly interpreter. The QMNIST command uses batched evaluation and compares the first 64 examples per entry with Jelly. Combine `--qmnist --full` for a full interpreter check.

```sh
wc -c entries/j147.jelly
uv run --python 3.12 --with-requirements requirements-jelly.txt python verify_jelly.py --full
uv run --python 3.12 --with-requirements requirements-jelly.txt python verify_jelly.py --qmnist
```

## Python · 149 bytes · 95.40%

```python
from pylab import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@irfftn(X*d(d(X**.811))).T[:3,:3].flat)
```

Supply one 28 × 28 NumPy `uint8` image as `X`, with white ink on black and the original 0–255 range. The prediction is stored in `p`. Keep the leading space in the byte string. Byte counts include imports, weights and inference logic, with LF line endings and no final newline. They exclude the Python runtime, packages and evaluation harness.

| Entry | Bytes | MNIST | QMNIST extra 50k |
|---|---:|---:|---:|
| [AjanRaj](baselines/ajanraj143.py) | 143 | 95.31% | 94.472% |
| [m145](m145.py) | 145 | 95.34% | — |
| [m146](m146.py) | 146 | 95.34% | — |
| [m147](m147.py) | 147 | 95.38% | 94.528% |
| [m148](m148.py) | 148 | 95.39% | 94.518% |
| [m149](m149.py) | 149 | 95.34% | — |
| [g149](entries/g149.py) | 149 | **95.40%** | 94.518% |
| [d143](entries/d143.py) | 143 | 95.25% | 94.600% |
| [d147](entries/d147.py) | 147 | 95.19% | **94.618%** |

**g149** is the highest scoring Python entry here. It uses [AjanRaj’s weights](https://x.com/ajanraj25/status/2137349217542668606) and raises the image to a fractional power before computing gradients. This gives faint strokes more weight relative to bright ones. Moving from 0.81 to 0.811 fixed one digit on MNIST and left the total unchanged on QMNIST. The [201-point sweep](results/fine.txt) included public scores. Eight exponents tied for first on MNIST and 0.811 maximized the smooth training score. The one-digit difference is too small to establish a general advantage.

**d147** got 45 more right than m147 on QMNIST and 19 fewer on MNIST. Both d143 and d147 use a new 54-byte weight string obtained by [distillation](EXPERIMENTS.md). Their source contains four control characters. Download the files directly to preserve them. The teacher model is only used during training.

The 145-byte variant adjusts one weight byte and adds the input back before the inverse transform. The 146-byte version escapes the control character. The m149 version uses NumPy alone. These three entries give identical predictions on MNIST.

### Reproduce Python results

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify.py
uv run --python 3.12 --with-requirements requirements.txt python verify.py --qmnist
uv run --python 3.12 --with-requirements requirements.txt python sweep.py
uv run --python 3.12 --with-requirements requirements.txt python sweep.py --fine
```

Alternatively, install `requirements.txt` and run `python verify.py`. Use `--numpy-only` to check just m149. The scripts download and verify the datasets and cache them under `~/.cache/mnist-golf`. See the [MNIST](results/mnist.txt), [QMNIST](results/qmnist.txt) and [sweep](results/sweep.txt) logs.

The MNIST test score has been viewed repeatedly during development. The extra QMNIST examples were evaluated after the candidates were fixed. [Sources and credits](SOURCES.md) cover the published classifiers by Miles Cranmer, Solstice and AjanRaj.
