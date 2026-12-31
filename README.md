# ByteDigits · Ring46

[English](README.en.md) · [46 字节程序](research/ring/ring46.r4) · [原理与实验](research/ring/README.md) · [指令表](research/ring/RASTER4.md) · [完整成绩](research/ring/scores.txt)

**用 26 个数表示一个手写数字，用 260 个开关区分十个数字。** Ring46 在 MNIST 测试集上答对了 **9,574 / 10,000** 张，准确率 **95.74%**。

<p align="center"><img width="840" src="research/ring/Ring46-ZH.gif" alt="放大手写 8 的底部，计算两个方向差，观察一个特征如何把预测从 9 变成 8"></p>

## 为什么这张图是 8

在图中标出的点上，左右两个像素的亮度之和是 508，上下两个像素只有 13，相减得到 **+495**。这个数告诉我们这里有一笔横线。再用同样的方法比较两条对角线，就能用两个带正负号的数描述一小段笔画。

把这些差值乘以中心亮度，按校正后的位置汇总到 13 个地方。每个数字都有 26 个开关，决定哪些数加入自己的总分。**底部中间的横竖差，8 计入，9 跳过。** 只去掉这一项，模型就把图里的 8 认成了 9。对验证集的 10,000 张图也做这个实验，模型净少答对了 285 张。[查看对照](research/ring/controls.txt)

## 46 字节怎么算

| 内容 | 大小 |
|---|---:|
| 10 个数字 × 26 个开关 | 260 位 |
| 指令和操作数 | 104 位 |
| 末尾补齐 | 4 位 |
| **程序合计** | **368 位 / 46 字节** |

我们为这次实验设计了 [Raster4](research/ring/RASTER4.md)，一门处理二维数组的小语言。46 字节包含全部权重和推理指令。[解释器](research/ring/raster.py)另计 **4,580 字节**，两份文件共 4,626 字节，运行依赖 Python 和 NumPy。[榜单](https://github.com/paperpaper886/mnist-byte-golf-bench#rules)按程序文件计分，新语言需人工复核。

## 复测

| 数据 | 本地正确数 | 准确率 |
|---|---:|---:|
| MNIST 测试集 | 9,574 / 10,000 | 95.74% |
| QMNIST 额外测试集 | 47,674 / 50,000 | 95.348% |
| 上下左右各平移一个像素 | 38,296 / 40,000 | 95.74% |
| MNIST-C 15 种扰动 | 113,845 / 150,000 | 75.90% |

在仓库根目录运行下面的命令。第一条只做离线测试，第二条会在首次运行时下载并校验 MNIST 和 QMNIST。评测逐张运行字节码，并用独立的像素加减实现核对预测。

```sh
uv run --python 3.12 --with-requirements requirements.txt python -m unittest research.ring.test_ring
uv run --python 3.12 --with-requirements requirements.txt python -m research.ring.verify --extra
```

[训练、扰动测试和动画复现](research/ring/README.en.md#reproduce) · [数据与技术说明](SOURCES.md) · [旧主线归档](https://github.com/Kane1440/ByteDigits/tree/archive/diagonal81)
