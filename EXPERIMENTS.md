# Experiments

## What changed

The input is a single MNIST digit. The classifier computes gradients twice, multiplies by the original image, applies an inverse real FFT, then takes a 3 × 3 × 2 × 3 block. The 54 bytes from AjanRaj expand into a 10 × 54 integer matrix by raising each byte to powers 11 through 20 in signed 64-bit arithmetic. Overflow is part of the model. Changing the arithmetic to Python arbitrary-precision integers changes the predictions.

The two leading entries change only the brightness mapping inside the derivatives.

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

Only the selected entries and brightness sweeps are included as runnable experiments. The public scores are exploratory. The [QMNIST check](results/qmnist.txt) uses the additional 50,000 digits only, after the entries were fixed. The 148-byte entry got 23 more right than the 143-byte baseline and five fewer right than the 147-byte entry.
