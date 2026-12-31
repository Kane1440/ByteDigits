# ByteDigits

[English](README.en.md) · [训练与对照实验](EXPERIMENTS.md) · [技术来源](SOURCES.md)

## Ring46 · 是 8 还是 9？看最下面这一笔

[Ring46](research/ring/README.md) 用 13 个位置的两种笔画方向差识别手写数字。每个候选数字只存 26 个开关。MNIST 测试集答对 **9,574 / 10,000**，QMNIST 额外五万张答对 **47,674 张**。

[程序](research/ring/ring46.r4)连同全部权重共 **46 字节**。本次实验设计的 [Raster4 解释器](research/ring/raster.py)另计 **4,580 字节**。以上为本地复测结果。

<p align="center"><img width="820" src="research/ring/Ring46-ZH.gif" alt="底部横竖差让手写 8 超过 9"></p>

[方法和对照](research/ring/README.md) · [指令表](research/ring/RASTER4.md) · [复测记录](research/ring/scores.txt)

## Jelly 版本

**Diagonal81 用 81 字节识别手写数字。** 输入是一张 28 × 28 灰度图。43 字节负责处理图像、解码和打分，另外 38 字节存下全部权重。

| 程序 | 大小 | MNIST 测试集 | QMNIST 额外 5 万张 |
|---|---:|---:|---:|
| [Diagonal81](entries/diagonal81.jelly) · 新版 | **81 字节** | 95.10% | 94.246% |
| [j147](entries/j147.jelly) · 旧版最高分 | 147 字节 | **97.54%** | **97.094%** |

[各期动画和生成方法](promo/README.md)

## 两条对角线如何辨认一笔

一条笔画有两侧。从浅到深和从深到浅，亮度变化的方向正好相反。Diagonal81 在每个 2 × 2 小块里算两条对角线的亮度差，合成复数再平方。这样笔画两侧的信号就能相加。经过低频投影，十个数字总共只用 302 个二值权重打分。

训练时同时搜索两种不同大小的投影网格。先把大网格中位置相同的特征移到小网格里，再交替调整某个特征对十个数字的作用，以及某个数字用到的全部特征。推理时只用 5 × 5 的网格。[查看训练与对照实验](EXPERIMENTS.md#training)

在 [MNIST-C 的 15 种扰动](results/diagonal-mnist-c.txt)下，Diagonal81 平均答对 **81.10%**。亮度变化时为 94.38%，平移时降到 41.53%。[测试方法](EXPERIMENTS.md#mnist-c)

## 复测

在仓库根目录运行。第一条命令打印新版源码，第二条逐张复核新版预测，第三条复核旧版。首次评测会下载并校验数据。

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --source
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --size 147 --full
```

两个程序的 10,000 个 MNIST 测试预测都已用原版 Jelly 逐张核对。QMNIST 通过 NumPy 批量计算，逐个程序核对前 64 张。文件按 Jelly 单字节码表计数，包含推理逻辑和权重。训练只读 MNIST 训练集，开发过程中看过公开测试分数。

[新版验证记录](results/diagonal.txt) · [训练代码](research/train_diagonal.py) · [旧版验证记录](results/j147.txt) · [旧版演示](promo/media/ByteDigits-ZH-loop.gif)
