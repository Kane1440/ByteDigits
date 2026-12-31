<h1 align="center">ByteDigits</h1>

<p align="center">
  <strong>一个视觉识别程序能有多小？</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="research/ring/README.md"><strong>Ring46</strong></a> ·
  <strong>46 字节</strong> Raster4 字节码 ·
  <strong>260</strong> 个二值权重 ·
  MNIST <strong>95.74%</strong>
</p>

<p align="center">
  <img width="800" src="research/ring/Ring46-ZH.gif" alt="手写 8 底部的一横如何改变 Ring46 对 8 和 9 的判断">
</p>

## Ring46 如何区分 8 和 9？

字节有限时，图像中的哪些信息值得保留？Ring46 选择了笔画的方向和位置。它在 13 个位置比较横向与纵向、两条对角线上的笔画强弱，把一张手写数字图压缩成 **26 个数**。

每个数字用 26 个开关选出要相加的数，总分最高的数字胜出。动画中，底部正中的横竖差给 8 加分，9 则跳过这一项。**只把这一个数置零，预测就从 8 变成了 9。**

## 测试结果

| 数据 | 本地答对 | 准确率 |
|---|---:|---:|
| MNIST 测试集 | 9,574 / 10,000 | **95.74%** |
| QMNIST 额外样本 | 47,674 / 50,000 | 95.35% |
| 上下左右各平移一像素 | 38,296 / 40,000 | 95.74% |
| MNIST-C 的 15 种扰动 | 113,845 / 150,000 | 75.90% |

背景变化是主要弱点。雾化时，准确率降到 27.86%。[逐项成绩](research/ring/scores.txt) · [榜单投稿 #26](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26)

## Raster4 如何省下字节？

我们为 ByteDigits 设计了 [Raster4](research/ring/RASTER4.md)，每个操作码占 4 位。Ring46 在每个像素周围采样八个点，算出两组方向差，再乘以中心亮度。这段计算连同参数只占 **3 字节**。

[程序](research/ring/ring46.r4)的 **46 字节**包含全部权重和推理指令。按[榜单规则](https://github.com/paperpaper886/mnist-byte-golf-bench#rules)，[解释器](research/ring/raster.py)另计 **4,580 字节**。运行需要 Python 和 NumPy。

## 愿景

**从 0 和 1 出发，机器也会发明「像素」和「笔画」吗？**

人类用来理解世界的抽象，未必是机器建模时最高效的选择。Ring46 从样本中学会了如何组合 26 个数。至于提取哪些量、用多少维来表示一张图，仍由我们决定。

我们想把[启发式学习](research/ring/README.md#启发式学习与权重优化)从改写程序扩展到设计语言。给智能体原始信号、任务反馈和计算预算，让它自己发现比特之间的关系，选择表征的维度，再把不同任务中反复出现的运算提炼成新指令。

一条为识别笔画而发明的指令，能否帮机械手从触觉信号中察觉物体正在滑动？我们会在这样的新任务上检验这些抽象。精度相同时，我们比较整组程序的总字节数，也把共享解释器的大小算进去。

## 快速复测

在仓库根目录用 `uv` 运行以下命令。首次执行会下载并校验 MNIST。输出应包含 `test 9574/10000`。

```sh
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify
```

## 研究资料

[原理与消融实验](research/ring/README.md) · [训练与复现](research/ring/README.md#复现) · [字节码逐条解读](research/ring/RASTER4.md#ring46-disassembly) · [数据与来源](SOURCES.md) · [历史版本](https://github.com/Kane1440/ByteDigits/tree/archive/diagonal81)
