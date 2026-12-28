# Experiments

## What changed

The input is a single MNIST digit. The classifier computes gradients twice, multiplies by the original image, applies an inverse real FFT, then takes a 3 × 3 × 2 × 3 block. The 54 bytes from AjanRaj expand into a 10 × 54 integer matrix by raising each byte to powers 11 through 20 in signed 64-bit arithmetic. Overflow is part of the model. Changing the arithmetic to Python arbitrary-precision integers changes the predictions.

The original m147 and m148 entries change only the brightness mapping inside the derivatives.

| Expression before the inverse transform | Bytes in classifier | MNIST correct |
|---|---:|---:|
| `X*d(d(X))` | 143 | 9,531 |
| `X*d(d(X**.8))` | 147 | 9,538 |
| `X*d(d(X**.81))` | 148 | 9,539 |

For instance, a pixel at one quarter of peak brightness goes from 25% to about 32.5% relative brightness with the 0.81 exponent. The outer multiplier still uses the unmodified image.

## Searching the exponent

The initial [four-point sweep](search.py) compared powers 1, 0.9, 0.8 and 0.7 using all 60,000 training examples. The follow-up [fine sweep](sweep.py) evaluates 0.70 through 0.90 in increments of 0.01. It uses the first 50,000 training examples to choose the exponent and the last 10,000 as a diagnostic. The diagnostic split was also part of earlier experiments, so it is not a fresh holdout.

For a fixed image, everything after the inner brightness transform is linear in its 784 transformed pixels. We move the Fourier projection and finite differences onto the class weights using their adjoints. We then add the resulting contributions for pixels of each gray level. A single multiplication of this 10 × 256 table by 21 candidate brightness curves gives all class scores. The script checks its predictions for 0.8 on the first 200 examples against the original Python entry.

For each example the margin is the true class score minus the strongest competing score, using scores with the sign flipped so the largest wins. The reference scale is the RMS of the 54 features at exponent 0.8 with the inner image divided by 255. The sweep sums `tanh(10 * margin / scale)`. This gives more influence to near ties than to examples already far from the decision boundary.

| Exponent | First 50k correct | Last 10k correct | Smooth score |
|---|---:|---:|---:|
| 0.80 | 47,229 | 9,520 | 44,378.1411 |
| 0.81 | 47,229 | 9,517 | 44,378.3669 |
| 0.82 | 47,230 | 9,514 | 44,378.2241 |

The smooth criterion selects 0.81. Raw accuracy alone on those first 50,000 examples would have selected 0.82. The differences are small. [Full table](results/sweep.txt).

## Other approaches tried locally

* Compared absolute gradients, squared gradients, products of directional gradients and different Fourier slices with a fitted linear readout. Continuous-weight results were only a screening tool. The 149-byte limit also has to accommodate the classifier weights.
* Searched nearby byte changes jointly using a second-order approximation to the classification loss. One three-byte change scored 95.16% on MNIST. Two versions optimized with small affine perturbations both scored 95.23%.
* Explored integer quantization, bitwise brightness mappings and fractional powers. Several close variants were scored on the same public MNIST test set. A power of 0.825 reached the same 9,539 correct as 0.81 and took one more byte.

The public scores are exploratory. The [QMNIST check](results/qmnist.txt) uses the additional 50,000 digits only, after the entries were fixed. The 148-byte entry got 23 more right than the 143-byte baseline and five fewer right than the 147-byte entry.

## Distilling a larger classifier into 54 bytes

[d143](entries/d143.py) and [d147](entries/d147.py) share a new weight string. Thirteen of its 54 bytes differ from the AjanRaj baseline. The files contain four raw control characters. Download them as files to preserve the byte count. Each runs alone with PyLab and a single image.

The teacher corrects slant, extracts gradient products and projects them onto sine functions. The student keeps the original 54 features. The search combines 60% one-hot labels and 40% soft teacher targets on the first 50,000 training images. It starts at 27 [saved checkpoints](research/starts.hex) from earlier local searches. Each step estimates the gradient and Hessian on a random batch. A C++ routine proposes byte substitutions by annealing a quadratic approximation to the loss. The Python code also crosses high-ranking strings and scores candidates on difficult examples. The search uses exponent 0.81. We evaluated the same weights with and without a brightness transform.

| Entry | Exponent | First 50k train | Last 10k train | MNIST test | QMNIST extra |
|---|---:|---:|---:|---:|---:|
| d143 | 1 | 47,281 | 9,533 | 9,525 | 47,300 |
| d147 | 0.7 | 47,301 | 9,540 | 9,519 | 47,309 |

Training counts use the batched float32 feature approximation. Both test columns come from executing each submitted source file on every image. Against m147, d147 fixed 630 errors and introduced 585 on QMNIST, a net gain of 45 on 50,000 examples. On MNIST it fixed 102 and introduced 121. The results do not establish a consistent advantage. In particular, the last 10,000 training images have been used in previous searches.

To repeat the search from the saved checkpoints, install a C++17 compiler and run this command on macOS or Linux.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --python 3.12 --with-requirements requirements.txt python research/distill.py
```

The [reference log](results/distill.txt) includes the final weights in hexadecimal. Local runs with Python 3.12 and 3.14 and Apple Clang reproduced the same weights. Floating-point arithmetic and the C++ implementation of random shuffling can vary by platform. Running verify.py requires no compiler.

## A 149-byte entry with exponent 0.811

We used the same smooth training objective on a grid of 201 exponents from 0.700 to 0.900 in steps of 0.001. The [full grid](results/fine.txt) includes public test results. We inspected them during selection, so the 95.40% score is exploratory. Exponents 0.811 through 0.818 tied at 9,540. Among the eight, 0.811 gave the most correct predictions on the first 50,000 training examples. It also maximized the existing smooth training objective across all 201 choices.

| Exponent | First 50k correct | Last 10k correct | Smooth score | Public correct |
|---|---:|---:|---:|---:|
| 0.810 | 47,229 | 9,517 | 44,378.36689 | 9,539 |
| 0.811 | 47,231 | 9,516 | 44,378.36870 | 9,540 |
| 0.812 | 47,230 | 9,515 | 44,378.36697 | 9,540 |

[The actual 149-byte source](entries/g149.py) fixed one more digit with no regressions on MNIST compared with m148. The 0.811 exponent uses the last available byte. The weight string is unchanged. Run `python sweep.py --fine` for the grid and `python verify.py` for per-image execution.

Additional local trials crossed the 13 differing bytes of the baseline and distilled models. All 8,192 combinations were screened on a training subset before progressively rescoring the finalists. The original distilled string retained the highest combined accuracy and confidence score for exponents 0.7, 0.81 and 1. We also tried changing the directional gradient spacing and adding a constant before the inverse transform. Adding 3 at exponent 0.8 tied m148 at 9,539 and cost one more byte.

## Jelly in 147 bytes

[Solstice's 128-byte program](https://x.com/SolsticeEm73365/status/2137422133123063925) has 72 weight codes. Each code generates ten coefficients by taking the sine of its first ten integer powers. The readout uses a truncated dot product against three projected gradient channels. This leaves room for more features without changing the projection.

1. We extended the initial vector to 90 codes with zeros. We optimized a regularized second-order approximation on the first 50,000 training images. We used the remaining 10,000 for diagnostics. The selected run changed 10 of the 72 starting codes and used 15 additional positions after pruning. Trailing codes 0 and 1 give the same contribution to every class, so their three final positions were removed.
2. The baseline shifts image rows according to a mixed moment divided by a fixed million. The new version divides by 38 times the image's total brightness. This keeps darker, heavier strokes from producing larger shifts just because they contain more ink. The four extra code bytes bring the total to 147.
3. We compared multiple weight searches and divisors on public MNIST. Its score is exploratory. The two files were fixed before comparing them on QMNIST extra. We used the original interpreter on every MNIST example and a batched NumPy translation on QMNIST, checking its first 64 predictions per entry against Jelly.

| Program | Bytes | MNIST correct | QMNIST extra correct |
|---|---:|---:|---:|
| Solstice | 128 | 9,718 | 48,432 |
| j147 | 147 | 9,754 | 48,547 |

On MNIST j147 fixed 88 errors and introduced 52. On QMNIST extra it fixed 427 and introduced 312. The comparison uses a common 149-byte budget. The original is 19 bytes shorter.

The [search script](research/train_jelly.py) reproduces the selected weight run and applies the selected divisor. It requires a C++17 compiler. The [reference output](results/jelly-train.txt) records the resulting file in hex. Random shuffling and linear algebra can differ across platforms. The scored Jelly program has no dependency on these search tools.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --python 3.12 --with-requirements requirements-jelly.txt python research/train_jelly.py
```
