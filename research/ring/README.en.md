# Ring46 · Why does the bottom stroke turn a 9 into an 8?

[ByteDigits home](../../README.en.md) · [中文](README.md) · [Program](ring46.r4) · [Language](RASTER4.md) · [Interpreter](raster.py) · [Results](scores.txt)

The classifier reduces an image to 26 signed numbers. Each digit gets 26 switches, one per number. Sum the selected values and return the digit with the highest score.

## One decision

The [animation](Ring46-EN.gif) follows MNIST test image 61. At row 20, column 11, the center intensity is 254. The left and right samples sum to 508. Up and down sum to 13. The two diagonal pairs sum to 334 and 410. Multiplying the differences by the center gives two signed responses, 254 × 495 and 254 × (−76). The second Fourier harmonic of the eight samples computes both differences in one operation.

Center, deskew and rescale the coordinates. Pool both responses onto a three-column, five-row Gaussian grid, giving closer sites more weight. Drop the middle and bottom-right sites. Read the 13 axial contrasts first, then the 13 diagonal contrasts.

The bottom-middle axial contrast adds 663,808 points to the 8 score and zero to the 9 score. With this one value set to zero, 9 beats 8 by 246,304. With all features present, 8 beats 9 by 417,504. All ten scores are recomputed. Scores are rounded, and the illustration was chosen after freezing the entry.

## Byte count and scope

The [program](ring46.r4) holds 260 bits of binary weights, 104 bits of instructions and operands, and four padding bits. That totals **46 bytes**. Raster4 is a new domain-specific language designed for this experiment. The [interpreter](raster.py) adds **4,580 bytes** for a total of **4,626 bytes** before Python and NumPy. It provides operations useful for image processing, including spatial pooling. It contains no learned parameters, digit templates or fixed classifier. The [benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench#submit-an-entry) counts program bytes and requires manual review for other languages. All results here are local measurements.

The design combines signed perpendicular comparisons from earlier ByteDigits experiments with a spatial grid and explicitly stored binary decisions. Local Fourier features in digit recognition have [prior literature](https://ijece.iaescore.com/index.php/IJECE/article/view/33638). The entry runs without any other classifier or external weights.

## Heuristic learning and weight optimization

**Do horizontal and vertical strokes need separate numbers?** An early experiment kept one value for how much the horizontal response exceeded the vertical one and another for the reverse. The pixel above would give `(495, 0)`. Ring46 keeps a single signed value, `+495`. Doing the same for the diagonals leaves two numbers per position. The tradeoff is that horizontal and vertical responses in the same region can cancel each other out.

This is where we used [heuristic learning](https://trinkle23897.github.io/learning-beyond-gradients/). We worked with a coding agent to revise the sampling, direction comparisons and spatial pooling in response to validation scores and program size. The selected program extracts 26 values at 13 positions.

**Which values should count toward an 8?** With the representation fixed, the [training script](train.py) fits 260 binary weights to labeled examples. It starts with random weights, uses gradient updates to push them toward zero or one, then rounds them to binary values. The [discrete search](search.py) recombines candidates, flips bits and uses [gradients and curvature](optimization.py) to estimate the cost of changes during [simulated annealing](quench.cpp). Inference reads the learned bits directly from the program.

## Selection and results

We fit the switches on the first 50,000 MNIST training images using the ByteDigits [bit optimizer](search.py). The last 10,000 training images were reused to compare configurations and seeds. Three candidates at 44, 46 and 47 bytes got 9,536, 9,585 and 9,595 validation cases right. We chose the shortest of these above the 95.4% validation target and froze it before scoring this program on the test split. Earlier ByteDigits experiments had public test scores. The training command reproduces the selected run, with seed 312 and 550 search rounds.

| Split | Correct | Accuracy |
|---|---:|---:|
| Fit | 47,464 / 50,000 | 94.928% |
| Validation | 9,585 / 10,000 | 95.85% |
| MNIST test | 9,574 / 10,000 | **95.74%** |
| QMNIST extra | 47,674 / 50,000 | 95.348% |
| One pixel in four directions | 38,296 / 40,000 | 95.74% |
| MNIST-C, 15 corruptions | 113,845 / 150,000 | 75.8967% |

[Fixed-weight controls](controls.txt) on the validation split show how much this model relies on each group. Removing the single contrast in the animation costs 285 net correct answers. Removing all diagonal contrasts costs 760. Background changes are a weakness. Brightness scores 50.32%, stripe 32.15% and fog 27.86%.

The evaluator checks [explicit pixel sums](model.py) against the actual bytecode interpreter on every image. All 310,000 predictions agree, including the fit and validation splits. There are no ties for the maximum. A blank input would return 0.

## Reproduce

Run from the repository root. The interpreter accepts a nonempty 2-D numeric array saved as a NumPy file. For MNIST use the original 28 × 28 uint8 array. With Python 3.12 and NumPy 2.5.5 installed, a single example runs with the following command.

```sh
python research/ring/raster.py research/ring/ring46.r4 image.npy
```

For the tests and evaluation, only NumPy is needed. The [data reader](../../data.py) downloads and checks MNIST and QMNIST on first use.

```sh
uv run --python 3.12 --with-requirements requirements.txt -m unittest research.ring.test_ring
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.controls
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify --extra
```

<details>
<summary>Evaluate all 15 MNIST-C corruptions</summary>

Download the [MNIST-C archive](https://zenodo.org/records/3239543). The evaluator skips the identity split.

```sh
mkdir -p .cache
curl -fL 'https://zenodo.org/records/3239543/files/mnist_c.zip?download=1' -o .cache/mnist_c.zip
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify --mnist-c .cache/mnist_c.zip
```

</details>

<details>
<summary>Retrain and compare the program byte for byte</summary>

Training uses the [bit optimizer](search.py), a C++17 compiler and the pinned NumPy version in [requirements.txt](../../requirements.txt). The selected run reproduced the exact file on Apple silicon with Python 3.12.16. Different floating-point libraries or compiler settings may change the optimization path.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.train
cmp .cache/retrained/ring46.r4 research/ring/ring46.r4
```

</details>

<details>
<summary>Render the English and Chinese animations</summary>

The Chinese animation requires PingFang SC or Noto Sans CJK.

```sh
uv run --python 3.12 --with-requirements requirements.txt --with Pillow==12.3.0 -m research.ring.render
```

</details>

The animations enlarge and annotate a digit from [MNIST](https://yann.lecun.com/exdb/mnist/) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The animations are available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
