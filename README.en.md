<h1 align="center">ByteDigits</h1>

<p align="center">
  <strong>How small can a vision program be?</strong> · <a href="README.md">中文</a>
</p>

<p align="center">
  <a href="research/ring/README.en.md"><strong>Ring46</strong></a> ·
  <strong>46 bytes</strong> of Raster4 bytecode ·
  <strong>260</strong> binary weights ·
  <strong>95.74%</strong> on MNIST
</p>

<p align="center">
  <img width="800" src="research/ring/Ring46-EN.gif" alt="A horizontal stroke near the bottom of a handwritten 8 changes the prediction from 9 to 8">
</p>

## How does Ring46 tell an 8 from a 9?

Which details are worth keeping when every byte counts? Ring46 keeps stroke direction and location. At 13 positions it compares horizontal strokes with vertical ones and the two diagonals with each other. That leaves **26 numbers** for the entire image.

Each digit has 26 switches that select which numbers to add. The highest score wins. In the animation, the bottom-center contrast adds to the score for 8 while 9 skips it. **Set just that value to zero and the prediction changes from 8 to 9.**

## Results

| Dataset | Correct locally | Accuracy |
|---|---:|---:|
| MNIST test | 9,574 / 10,000 | **95.74%** |
| QMNIST extra | 47,674 / 50,000 | 95.35% |
| One-pixel shifts in four directions | 38,296 / 40,000 | 95.74% |
| MNIST-C, 15 corruptions | 113,845 / 150,000 | 75.90% |

Background changes are a weakness. Accuracy drops to 27.86% under fog. [Full results](research/ring/scores.txt) · [Benchmark submission #26](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26)

## How does Raster4 save space?

We designed [Raster4](research/ring/RASTER4.md) for ByteDigits. Each opcode takes four bits. Ring46 samples eight neighbors, extracts both directional contrasts and multiplies them by the center intensity. That sequence fits in **3 bytes**, including operands.

The **46-byte [program](research/ring/ring46.r4)** includes every weight and inference instruction. Under the [benchmark rules](https://github.com/paperpaper886/mnist-byte-golf-bench#rules), the **4,580-byte [interpreter](research/ring/raster.py)** is counted separately. It runs on Python and NumPy.

## Vision

**Starting from bits, would a machine invent pixels and strokes?**

The abstractions we find intuitive may be costly for a machine to use. From labeled examples, Ring46 learned how to combine 26 numbers. We still chose what to measure and how many dimensions to use.

We want to extend [heuristic learning](research/ring/README.en.md#heuristic-learning-and-weight-optimization) from rewriting programs to designing the language itself. Given raw signals, feedback and a compute budget, an agent could discover relationships between bits, choose the dimensionality of its representation and turn operations that recur across tasks into new instructions.

Could an instruction invented to recognize pen strokes help a robotic hand sense when an object starts to slip? We want to test these abstractions on unfamiliar tasks like this one and measure how many bytes they save at the same accuracy, counting all the programs and their shared interpreter.

## Quick start

Run this command with `uv` from the repository root. It downloads and verifies MNIST on first use. Look for `test 9574/10000` in the output.

```sh
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify
```

## Research

[Method and controls](research/ring/README.en.md) · [Training and reproduction](research/ring/README.en.md#reproduce) · [Disassembly](research/ring/RASTER4.md#ring46-disassembly) · [Sources](SOURCES.md) · [Earlier versions](https://github.com/Kane1440/ByteDigits/tree/archive/diagonal81)
