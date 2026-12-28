# ByteDigits · 不到 150 字节的 MNIST 分类器

[English](README.en.md) · [代码来源](SOURCES.md) · [实验记录](EXPERIMENTS.md)

<p align="center">
  <img src="promo/media/ByteDigits-ZH-loop.gif" width="560" alt="手写数字经 87 个特征分类，底部是完整的 147 字节 Jelly 源码">
</p>
<p align="center">
  <strong>下载 20 秒演示视频</strong> &nbsp; <a href="promo/media/ByteDigits-ZH.mp4?raw=true">中文 MP4</a> &nbsp;·&nbsp; <a href="promo/media/ByteDigits-EN.mp4?raw=true">English MP4</a>
</p>

## Jelly 版 · 147 字节 · 97.54%

[参赛文件](entries/j147.jelly)在 MNIST 测试集上答对 **9,754 / 10,000** 张，比 [Solstice 的 128 字节版本](https://x.com/SolsticeEm73365/status/2137422133123063925)多用 19 字节，多认对 36 张。两份程序都包含权重和推理逻辑，输入是单张 28 × 28 的原始像素矩阵。

| 程序 | 字节 | [MNIST](results/jelly-mnist.txt) | [QMNIST 额外 5 万张](results/jelly-qmnist.txt) |
|---|---:|---:|---:|
| [Solstice](baselines/solstice128.jelly) | 128 | 97.18% | 96.864% |
| [j147](entries/j147.jelly) | 147 | **97.54%** | **97.094%** |

使用 Jelly 官方单字节编码计数。[UTF-8 阅读版](entries/j147.utf8.txt)占 271 字节。我们把权重从 72 个扩展到 87 个，并按图片总亮度调整倾斜校正。公开测试分数参与了选型。[实验记录](EXPERIMENTS.md)包含训练过程和结果。

在仓库根目录执行以下命令。第一轮用原版 Jelly 解释器逐张复核全部 MNIST 预测。第二轮用批量计算复测 QMNIST，并在每个版本的前 64 张上对照解释器。需要完整核对 QMNIST 时可同时传入 `--qmnist --full`。

```sh
wc -c entries/j147.jelly
uv run --python 3.12 --with-requirements requirements-jelly.txt python verify_jelly.py --full
uv run --python 3.12 --with-requirements requirements-jelly.txt python verify_jelly.py --qmnist
```

## Python 版 · 149 字节 · 95.40%

```python
from pylab import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@irfftn(X*d(d(X**.811))).T[:3,:3].flat)
```

输入 `X` 是一张 28 × 28、黑底白字、像素值为 0 到 255 的 NumPy `uint8` 图片。执行后 `p` 是预测数字。权重字符串开头有一个空格。文件按实际字节计数，使用 LF 换行，末行不加换行符。解释器、依赖库和评测脚本不计入。

### Python 各版本对比

| 源码 | 字节 | MNIST 正确率 | QMNIST 额外 5 万张 | 说明 |
|---|---:|---:|---:|---|
| [AjanRaj 基线](baselines/ajanraj143.py) | 143 | 95.31% | 94.472% | 评论区公开版本 |
| [m145](m145.py) | 145 | 95.34% | 未测 | 权重里有一个控制字符 |
| [m146](m146.py) | 146 | 95.34% | 未测 | 同一字符写成转义序列 |
| [m147](m147.py) | 147 | 95.38% | 94.528% | 亮度指数为 0.8 |
| [m148](m148.py) | 148 | 95.39% | 94.518% | 亮度指数为 0.81 |
| [m149](m149.py) | 149 | 95.34% | 未测 | 只依赖 NumPy，与 m145 逐张一致 |
| [g149](entries/g149.py) | 149 | **95.40%** | 94.518% | 亮度指数为 0.811 |
| [d143](entries/d143.py) | 143 | 95.25% | 94.600% | 蒸馏权重，直接对原图求梯度 |
| [d147](entries/d147.py) | 147 | 95.19% | **94.618%** | 蒸馏权重，亮度指数为 0.7 |

限用 Python 时，按 MNIST 分数选 **g149**。它比 m148 多用 1 字节，多认对 1 张，额外 5 万张上两者同分。公开测试集参与了选型，这一张的差距不足以说明泛化能力提升。

在 QMNIST 上，**d147** 比同样大小的 m147 多认对 45 张，在 MNIST 上少认对 19 张。d143 和 d147 的权重中有四个控制字符，建议直接下载文件。两者只在训练阶段用到更大的教师模型。[实验记录](EXPERIMENTS.md)包含训练方法、依赖和复现命令。

### 复现 Python 结果

在仓库根目录运行。首次运行会下载并校验数据，缓存放在用户目录下的 `.cache/mnist-golf`。

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify.py
uv run --python 3.12 --with-requirements requirements.txt python verify.py --qmnist
uv run --python 3.12 --with-requirements requirements.txt python sweep.py
uv run --python 3.12 --with-requirements requirements.txt python sweep.py --fine
```

使用已有 Python 环境时，可先运行 `python -m pip install -r requirements.txt`，再运行 `python verify.py`。只装了 NumPy 时可运行 `python verify.py --numpy-only`。

- [MNIST 实测输出](results/mnist.txt)及 [QMNIST 实测输出](results/qmnist.txt)记录了逐张运行的结果。
- [search.py](search.py) 用训练集粗筛亮度指数。[sweep.py](sweep.py) 用每个灰度值对分类得分的贡献，将 21 个指数放在一起计算。[查看扫描结果](results/sweep.txt)。

### 最后几个字节做了什么

m147 沿用 [AjanRaj 的 143 字节权重](https://x.com/ajanraj25/status/2137349217542668606)，只在求梯度前加上 `**.8`，相对增强较暗笔画。m148 把指数细化为 0.81。g149 再加一位，取 0.811。[扫描 201 个指数](results/fine.txt)时，0.811 到 0.818 在公开测试集上并列第一，0.811 的训练集平滑评分最高。三个版本都用原图乘二阶梯度，再做逆傅里叶变换，取 54 个特征。每个权重字节分别取 11 到 20 次幂，利用 64 位整数回绕生成十个类别的打分系数。

本项目沿用 [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563)、[Solstice](https://x.com/SolsticeEm73365/status/2137307196853739661) 和 [AjanRaj](https://x.com/ajanraj25/status/2137349217542668606) 的公开工作。多轮实验看过同一份 MNIST 测试集分数。额外的 50,000 张 QMNIST 图片只在候选确定后用于复测。
