# MNIST under 150 bytes

[English](README.en.md) · [代码来源](SOURCES.md) · [实验记录](EXPERIMENTS.md)

**148 字节，在 MNIST 标准测试集上答对 9,539 / 10,000 张。** 代码内含全部权重，预测时无需训练集或外部权重文件。

```python
from pylab import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@irfftn(X*d(d(X**.81))).T[:3,:3].flat)
```

输入 `X` 是一张 28 × 28、黑底白字、像素值为 0 到 255 的 NumPy `uint8` 图片。执行后 `p` 是预测数字。权重字符串开头有一个空格。文件按实际字节计数，使用 LF 换行，末行不加换行符。解释器、依赖库和评测脚本不计入。

## 哪个版本值得用

| 源码 | 字节 | MNIST 正确率 | QMNIST 额外 5 万张 | 说明 |
|---|---:|---:|---:|---|
| [AjanRaj 基线](baselines/ajanraj143.py) | 143 | 95.31% | 94.472% | 评论区公开版本 |
| [m145](m145.py) | 145 | 95.34% | 未测 | 权重里有一个控制字符 |
| [m146](m146.py) | 146 | 95.34% | 未测 | 同一字符写成转义序列 |
| [m147](m147.py) | 147 | 95.38% | **94.528%** | 亮度指数为 0.8 |
| [m148](m148.py) | 148 | **95.39%** | 94.518% | 亮度指数为 0.81 |
| [m149](m149.py) | 149 | 95.34% | 未测 | 只依赖 NumPy，与 m145 逐张一致 |

如果按标准 MNIST 得分，选 m148。如果还想省 1 字节，m147 表现相近。在标准测试集上，m148 改对了 m147 的 4 张错图，另有 3 张从对变错。在 [QMNIST 额外测试集](https://github.com/facebookresearch/qmnist#21-using-the-qmnist-extended-testing-set) 上，m148 少答对 5 张。这样的差距不足以说明哪个版本更能识别新样本。

## 复现

在仓库根目录运行。首次运行会下载并校验数据，缓存放在用户目录下的 `.cache/mnist-golf`。

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify.py
uv run --python 3.12 --with-requirements requirements.txt python verify.py --qmnist
uv run --python 3.12 --with-requirements requirements.txt python sweep.py
```

使用已有 Python 环境时，可先运行 `python -m pip install -r requirements.txt`，再运行 `python verify.py`。只装了 NumPy 时可运行 `python verify.py --numpy-only`。

- [MNIST 实测输出](results/mnist.txt)及 [QMNIST 实测输出](results/qmnist.txt)记录了逐张运行的结果。
- [search.py](search.py) 用训练集粗筛亮度指数。[sweep.py](sweep.py) 用每个灰度值对分类得分的贡献，将 21 个指数放在一起计算。[查看扫描结果](results/sweep.txt)。

## 四个多出来的字符做了什么

m147 沿用 [AjanRaj 的 143 字节权重](https://x.com/ajanraj25/status/2137349217542668606)，只在求梯度前加上 `**.8`，相对增强较暗笔画。m148 再将指数细化为 0.81。两者都用原图乘二阶梯度，再做逆傅里叶变换，取 54 个特征。每个权重字节分别取 11 到 20 次幂，利用 64 位整数回绕生成十个类别的打分系数。

本项目沿用 [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563)、[Solstice](https://x.com/SolsticeEm73365/status/2137307196853739661) 和 [AjanRaj](https://x.com/ajanraj25/status/2137349217542668606) 的公开工作。多轮实验看过同一份 MNIST 测试集分数。额外的 50,000 张 QMNIST 图片只在候选确定后用于复测。
