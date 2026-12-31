# ByteDigits experiments

[中文首页](README.md) · [English overview](README.en.md) · [Sources](SOURCES.md)

## Diagonal

**81 字节 = 43 字节逻辑 + 38 字节权重。** 整个 [Jelly 程序](entries/diagonal81.jelly) 接受一张 28 × 28 原始灰度图，输出 0 到 9 的类别。运行时没有外部权重文件。

1. **平滑。** 交替转置并将相邻行相加，重复八次，得到 24 × 24 的图，再逐像素开平方。
2. **提取方向。** 设相邻两行分别是 `a b` 和 `c d`。计算 `w = (a − d) + i(b − c)`。两个差分有相同的中心。用 `w²` 表示笔画的方向和强度，反向梯度会得到同一个值。Jelly 里的 `æịƝZṠæị¥Ɲ²` 用两次复数构造、一次共轭和一次平方实现这一步。
3. **压缩空间信息。** 对 23 × 23 的方向图沿两轴作正弦投影，基函数为 `sin(kj/10)`，其中 `k = 1…5`，`j = 1…23`。按解释器顺序交替展开实部与虚部，得到 50 个实数。数字 0 和 1 各用前 31 项，其余八个数字各用前 30 项。
4. **打分。** 十个数字共用特征，每个数字选取其中一部分求和。把 302 个二值系数按类别拼接为整数，用 Jelly 的 250 进制字面量存储。最高位固定为 1，避免解码时丢位。搜索时会排除过长的编码和会被解释为换行的字节。

[NumPy 实现](research/diagonal.py) 与 [单元测试](test_jelly.py) 覆盖全部 50 个通道、权重编解码、亮度缩放和并列最高分。测试集上没有并列，评测程序把并列视为未答对。

## Training

训练从 MNIST 的 60,000 张训练图开始。先在连续区间内优化，逐步加大对非二值系数的惩罚。二值化后，在小批量上用二阶近似提出多位翻转，再把入选方案放到全部训练图上比较。保留同时考虑正确数和不同尺度分类间隔的一组解。

[训练脚本](research/train_diagonal.py) 同时探索 6 × 6 和 5 × 5 两种正弦投影。两组特征的展开顺序不同。迁移权重时先按频率对及实部、虚部还原索引，再取 5 × 5 的共同区域。缺失的权重补零。

在小网格上，有些候选把权重位数尽量均分给十个数字，有些候选只缩短末尾类别。搜索时既能交换同一个数字的全部权重，也能交换同一项特征在十个数字上的权重。先暂时扩展到 310 位，再收缩到能装进 38 字节的 302 位。所有候选均从训练图片独立生成，不读取参赛程序或上一次搜索留下的权重。

在仓库根目录运行。训练需要 C++17 编译器，单独评测 Jelly 无需编译器。首次读取数据时下载到 `~/.cache/mnist-golf` 并校验。训练只会写入 `.cache/retrained/diagonal81.jelly`。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt python test_jelly.py
uv run --python 3.12 --with-requirements requirements.txt python research/train_diagonal.py
cmp entries/diagonal81.jelly .cache/retrained/diagonal81.jelly
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --full --extra
```

macOS、Apple Clang、Python 3.12.16 和 NumPy 2.5.5 环境下，重训文件与保存的程序逐字节相同。不同的浮点库和 C++ 随机排列实现可能改变搜索轨迹。[验证记录](results/diagonal.txt) 列出了文件和逐张预测的 SHA-256。

## Controls

**第四个像素有多大作用？** 对照组用 `d = b + c − a` 估计第四角。其他处理、训练种子、302 位权重预算与搜索轮数保持相同。对照组单独训练，用 NumPy 计分。下表中的“修正”和“新增错误”均以估算第四角为参照。

| 数据 | 估算第四角 | 读取第四角 | 修正 | 新增错误 |
|---|---:|---:|---:|---:|
| MNIST 训练集 60,000 张 | 56,527 | 56,546 | 704 | 685 |
| MNIST 测试集 10,000 张 | 9,500 | 9,510 | 101 | 91 |
| QMNIST 额外 50,000 张 | 47,079 | 47,123 | 593 | 549 |

单次配对实验中，读取第四角在测试集上净多答对 10 张。两种方法各自擅长的样本有明显差异，尚不能从这一次训练推断稳定优势。[原始计数](results/diagonal-ablation.txt)

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt python research/ablation.py
```

## Evaluation

默认验证 [Diagonal81](entries/diagonal81.jelly)。用 `--size 147` 切换到[旧版 j147](entries/j147.jelly)。两个程序共享解释器检查流程。默认核对前 64 张测试图，加 `--full` 逐张核对。加 `--extra` 另算训练集、QMNIST 额外集和单像素平移。

- QMNIST 只取原测试集重建部分之后的 50,000 张图。单独用 `--qmnist --full` 可逐张核对额外集。
- 平移测试将每张 MNIST 测试图分别向上、下、左、右移一像素，边缘补零。新版答对 37,126 / 40,000 张。
- 训练代码只读训练集。研发时看过多个设计的公开测试分数及额外集结果，分数应视为探索性结果。

## MNIST-C

在 150,000 张受扰动的图上，Diagonal81 答对 **121,656 张，平均 81.10%**。亮度变化为 94.38%，雾为 91.45%，条纹遮挡为 55.34%，平移为 41.53%。这里的平移使用数据集自带的图像，与上文单独移动一个像素的测试条件不同。[全部 15 项结果](results/diagonal-mnist-c.txt)

[MNIST-C 数据集](https://zenodo.org/records/3239543) 包含多种受损图像。评测时跳过原图组，取 15 种扰动各 10,000 张，沿用原测试集标签。默认用 NumPy 批量计算并用 Jelly 核对每组前 16 张，加 `--full` 可逐张核对。

```sh
mkdir -p .cache
curl -fL 'https://zenodo.org/records/3239543/files/mnist_c.zip?download=1' -o .cache/mnist_c.zip
uv run --python 3.12 --with-requirements requirements.txt python verify_jelly.py --mnist-c .cache/mnist_c.zip
```
