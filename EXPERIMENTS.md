# ByteDigits experiments

[中文首页](README.md) · [English overview](README.en.md) · [Sources](SOURCES.md)

## Diagonal

**82 字节 = 43 字节逻辑 + 39 字节权重。** 整个 [Jelly 程序](entries/diagonal82.jelly) 接受一张 28 × 28 原始灰度图，输出 0 到 9 的类别。运行时没有外部权重文件。

1. **平滑。** 交替转置并将相邻行相加，重复八次，得到 24 × 24 的图，再逐像素开平方。
2. **提取方向。** 设相邻两行分别是 `a b` 和 `c d`。计算 `w = (a − d) + i(b − c)`。两个差分有相同的中心。用 `w²` 表示笔画的方向和强度，反向梯度会得到同一个值。Jelly 里的 `æịƝZṠæị¥Ɲ²` 用两次复数构造、一次共轭和一次平方实现这一步。
3. **压缩空间信息。** 对 23 × 23 的方向图沿两轴作正弦投影，基函数为 `sin(kj/10)`，其中 `k = 1…6`，`j = 1…23`。按解释器顺序交替展开实部与虚部，得到 72 个实数。82 字节版只用前 31 个。
4. **打分。** 十个数字共用特征，每个数字选取其中一部分求和。把 310 个二值系数按类别拼接为整数，用 Jelly 的 250 进制字面量存储。最高位固定为 1，避免解码时丢位。搜索时会排除过长的编码和会被解释为换行的字节。

[NumPy 实现](research/diagonal.py) 与 [单元测试](test_jelly.py) 覆盖全部 72 个通道、权重编解码、亮度缩放和并列最高分。测试集上没有并列，评测程序把并列视为未答对。

## Training

训练从 MNIST 的 60,000 张训练图开始。先在连续区间内优化，逐步加大对非二值系数的惩罚。二值化后，在小批量上用二阶近似提出多位翻转，再把入选方案放到全部训练图上比较。保留同时考虑正确数和不同尺度分类间隔的一组解。

[训练脚本](research/train_diagonal.py) 从 342 位逐步缩减至 318 位，最终保留 310 位。每次从上一步保留最多 26 组候选，对每个类别优先保留排在前面的投影系数，再联合搜索。各阶段的随机种子和轮数固定在 `STAGES` 中。中间权重只保存在内存里。

在仓库根目录运行。训练需要 C++17 编译器，单独评测 Jelly 无需编译器。首次读取数据时下载到 `~/.cache/mnist-golf` 并校验。训练只会写入 `.cache/retrained/diagonal82.jelly`。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt python test_jelly.py
uv run --python 3.12 --with-requirements requirements.txt python research/train_diagonal.py
cmp entries/diagonal82.jelly .cache/retrained/diagonal82.jelly
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
```

macOS、Apple Clang、Python 3.12.16 和 NumPy 2.5.5 环境下，重训文件与保存的程序逐字节相同。不同的浮点库和 C++ 随机排列实现可能改变搜索轨迹。[验证记录](results/diagonal.txt) 列出了文件和逐张预测的 SHA-256。

## Controls

**第四个像素有多大作用？** 对照组用 `d = b + c − a` 估计第四角。其他处理、训练种子、310 位权重预算与搜索轮数保持相同。对照组单独训练，用 NumPy 计分。下表中的“修正”和“新增错误”均以估算第四角为参照。

| 数据集 | 估算第四角 | 使用真实第四角 | 修正 | 新增错误 |
|---|---:|---:|---:|---:|
| MNIST 测试集 10,000 张 | 9,464 | 9,500 | 213 | 177 |
| QMNIST 额外 50,000 张 | 47,124 | 47,162 | 1,004 | 966 |

这次训练多认对了 36 张 MNIST 和 38 张 QMNIST。这里只比较了一组固定种子，不能断言增益对每次训练都成立。[对照原始输出](results/diagonal-ablation.txt)

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt python research/ablation.py
```

## Evaluation

默认验证 [Diagonal82](entries/diagonal82.jelly)。用 `--size 147` 切换到[旧版 j147](entries/j147.jelly)。两个程序共享解释器检查流程。默认核对前 64 张测试图，加 `--full` 逐张核对。加 `--extra` 另算训练集、QMNIST 额外集和单像素平移。

- QMNIST 只取原测试集重建部分之后的 50,000 张图。单独用 `--qmnist --full` 可逐张核对额外集。
- 平移测试将每张 MNIST 测试图分别向上、下、左、右移一像素，边缘补零。新版答对 36,905 / 40,000 张。
- 训练代码只读训练集。研发时看过多个设计的公开测试分数及额外集结果，分数应视为探索性结果。

## MNIST-C

在 150,000 张受扰动的图上，Diagonal82 答对 **121,039 张，平均 80.69%**。亮度变化为 94.88%，雾为 91.93%，条纹遮挡为 59.30%，平移为 34.02%。这里的平移使用数据集自带的图像，与上文单独移动一个像素的测试条件不同。[全部 15 项结果](results/diagonal-mnist-c.txt)

[MNIST-C 数据集](https://zenodo.org/records/3239543) 包含多种受损图像。评测时跳过原图组，取 15 种扰动各 10,000 张，沿用原测试集标签。默认用 NumPy 批量计算并用 Jelly 核对每组前 16 张，加 `--full` 可逐张核对。

```sh
mkdir -p .cache
curl -fL 'https://zenodo.org/records/3239543/files/mnist_c.zip?download=1' -o .cache/mnist_c.zip
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --mnist-c .cache/mnist_c.zip
```
