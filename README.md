# ByteDigits

[English](README.en.md) · [训练与对照实验](EXPERIMENTS.md) · [技术来源](SOURCES.md)

**Diagonal82 用 82 字节识别手写数字。** 输入是一张 28 × 28 灰度图。43 字节负责处理图像、解码和打分，另外 39 字节存下全部权重。

| 程序 | 大小 | MNIST 测试集 | QMNIST 额外 5 万张 |
|---|---:|---:|---:|
| [Diagonal82](entries/diagonal82.jelly) · 新版 | **82 字节** | 95.00% | 94.324% |
| [j147](entries/j147.jelly) · 旧版最高分 | 147 字节 | **97.54%** | **97.094%** |

## 两条对角线如何辨认一笔

一条笔画有两侧。从浅到深和从深到浅，亮度变化的方向正好相反。Diagonal82 在每个 2 × 2 小块里算两条对角线的亮度差，合成复数再平方。这样笔画两侧的信号就能相加。做完低频投影，每个数字只需 31 个二值权重。

训练时从随机权重开始，逐步减少可用位数，每次都让十个数字重新分配权重。把第四个像素换成由另外三个像素推算的值，其他训练条件相同，在 MNIST 上会少答对 36 张。[查看对照结果](EXPERIMENTS.md#controls)

在 [MNIST-C 的 15 种扰动](results/diagonal-mnist-c.txt)下，Diagonal82 平均答对 **80.69%**。亮度变化时为 94.88%，平移时降到 34.02%。[测试方法](EXPERIMENTS.md#mnist-c)

## 复测

在仓库根目录运行。第一条命令打印新版源码，第二条逐张复核新版预测，第三条复核旧版。首次评测会下载并校验数据。

```sh
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --source
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --size 147 --full
```

两个程序的 10,000 个 MNIST 测试预测都已用原版 Jelly 逐张核对。QMNIST 通过 NumPy 批量计算，逐个程序核对前 64 张。文件按 Jelly 单字节码表计数，包含推理逻辑和权重。训练只读 MNIST 训练集，开发过程中看过公开测试分数。

[新版验证记录](results/diagonal.txt) · [训练代码](research/train_diagonal.py) · [旧版验证记录](results/j147.txt) · [旧版演示](promo/media/ByteDigits-ZH-loop.gif)
