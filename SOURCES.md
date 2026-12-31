# Sources and credits

## Method

The ByteDigits experiments compared local stroke directions using two perpendicular pairs. Ring46 keeps their signed differences and computes them together with a single Fourier mode over eight samples. It pools them at 13 locations and stores an explicit 10-by-26 bit matrix. The [instruction reference](research/ring/RASTER4.md) gives the exact equations. There is prior work on [local Fourier features for handwritten digits](https://ijece.iaescore.com/index.php/IJECE/article/view/33638).

The [optimizer](research/ring/search.py) adapts the project's earlier [binary weight search](https://github.com/Kane1440/ByteDigits/blob/afb38b78fafeaaa6688f928a5c6e5fdf0ecabebd/research/train_diagonal.py) to a dense binary matrix. The selected run starts with random weights. Its inputs are the first 50,000 MNIST training images and their labels. We used the remaining 10,000 training images for selection. We had seen public scores for earlier ByteDigits programs. Ring46 uses no external classifier, teacher predictions or pretrained weights. Development and evaluation used OpenAI Codex.

## Evaluation

The [benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench#rules) includes weights in the program size and excludes the language and its libraries. Raster4 was designed for this experiment. Its [interpreter](research/ring/raster.py) contains image-processing operations, including Gaussian pooling. The [program](research/ring/ring46.r4) supplies the processing sequence, geometry, number of classes and every trained bit. The two files are 4,580 and 46 bytes respectively.

The [data loader](data.py) checks the SHA-256 of the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and [QMNIST](https://github.com/facebookresearch/qmnist). QMNIST uses the last 50,000 test images, excluding the first 10,000 that reconstruct MNIST. The [MNIST-C](https://zenodo.org/records/3239543) measurement excludes the identity split. The repository contains no dataset archives.

## Animations

The [Chinese](research/ring/Ring46-ZH.gif) and [English](research/ring/Ring46-EN.gif) animations enlarge and annotate test example 61 from [MNIST](https://yann.lecun.com/exdb/mnist/) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The animations are available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
