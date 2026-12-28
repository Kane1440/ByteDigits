# MNIST under 150 bytes

[English](README.en.md) · [代码来源](SOURCES.md) · [实验记录](EXPERIMENTS.md)

**149 字节，MNIST 标准测试集 95.40%（9,540 / 10,000）。** 代码内含全部权重，预测时无需训练集或外部权重文件。

```python
from pylab import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@irfftn(X*d(d(X**.811))).T[:3,:3].flat)
```

输入 `X` 是一张 28 × 28、黑底白字、像素值为 0 到 255 的 NumPy `uint8` 图片。执行后 `p` 是预测数字。权重字符串开头有一个空格。文件按实际字节计数，使用 LF 换行，末行不加换行符。解释器、依赖库和评测脚本不计入。

## 哪个版本值得用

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

按 MNIST 挑战分数，选 **g149**。它比 m148 多用 1 字节，多认对 1 张，额外 5 万张上两者同分。公开测试集参与了选型，这一张的差距不足以说明泛化能力提升。

在 QMNIST 上，**d147** 比同样大小的 m147 多认对 45 张，在 MNIST 上少认对 19 张。d143 和 d147 的权重中有四个控制字符，建议直接下载文件。两者只在训练阶段用到更大的教师模型。[实验记录](EXPERIMENTS.md)包含训练方法、依赖和复现命令。

## 复现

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

## 最后几个字节做了什么

m147 沿用 [AjanRaj 的 143 字节权重](https://x.com/ajanraj25/status/2137349217542668606)，只在求梯度前加上 `**.8`，相对增强较暗笔画。m148 把指数细化为 0.81。g149 再加一位，取 0.811。[扫描 201 个指数](results/fine.txt)时，0.811 到 0.818 在公开测试集上并列第一，0.811 的训练集平滑评分最高。三个版本都用原图乘二阶梯度，再做逆傅里叶变换，取 54 个特征。每个权重字节分别取 11 到 20 次幂，利用 64 位整数回绕生成十个类别的打分系数。

本项目沿用 [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563)、[Solstice](https://x.com/SolsticeEm73365/status/2137307196853739661) 和 [AjanRaj](https://x.com/ajanraj25/status/2137349217542668606) 的公开工作。多轮实验看过同一份 MNIST 测试集分数。额外的 50,000 张 QMNIST 图片只在候选确定后用于复测。
