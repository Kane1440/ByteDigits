# Sources and credits

## Diagonal

The local differences are the classical [Roberts cross](https://homepages.inf.ed.ac.uk/rbf/HIPR2/roberts.htm). Diagonal computes both differences with complex constructors, squares the result to merge opposite gradient directions and jointly searches the remaining binary weights as the file shrinks. [A paired experiment](EXPERIMENTS.md#controls) measures the effect of using all four pixels.

The community [78-byte](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/6), [79-byte](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/17) and [78-byte v3](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/22) discussions informed our exploration of smoothing, sine projections and binary packing. A published program helped check an early feature implementation. Diagonal training starts from random values and uses MNIST training images. It reads no published programs, pretrained weights or teacher predictions.

## j147

The historical search started with the 72 weight codes and sine projection of [Solstice's 128-byte Jelly program](https://x.com/SolsticeEm73365/status/2137422133123063925). ByteDigits optimized and extended the weight vector to 87 codes and scaled the deskew denominator by the image's total brightness. The [original training record](https://github.com/Kane1440/ByteDigits/blob/30dea3e727f9159e062832f3b0a45afedcc7dc4e/EXPERIMENTS.md#jelly-in-147-bytes) remains in Git history.

## Evaluation

The [benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench) counts the original program file, including all weights. The interpreter is excluded. The [Jelly interpreter](https://github.com/DennisMitchell/jelly/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188) defines the single-byte code page.

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) is the Keras archive. For [QMNIST](https://github.com/facebookresearch/qmnist#21-using-the-qmnist-extended-testing-set) only the last 50,000 test images are scored. [The data loader](data.py) verifies downloads by SHA-256. The repository includes no dataset archives.
