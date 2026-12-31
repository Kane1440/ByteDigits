# Ring46 · 是 8 还是 9？看最下面这一笔

[ByteDigits 首页](../../README.md) · [English](README.en.md) · [46 字节程序](ring46.r4) · [解释器](raster.py) · [指令表](RASTER4.md) · [逐项成绩](scores.txt)

Ring46 把一张手写数字图变成 **26 个带正负号的数**。每个候选数字只用 26 位，决定哪些数计入自己的得分。所有候选里，总分最高的胜出。

## 从一个像素走到一次判断

[动画](Ring46-ZH.gif)取 MNIST 测试集索引 61。图上的亮点来自下方那一横。把它放大，中心亮度是 254，周围八个读数如下。横竖各走两格，斜线沿两个轴各走一格。

```text
           13
      127      204
 254      254      254
      206      207
            0
```

1. **比较方向。** 左右之和减去上下之和，得到 508 − 13 = **495**。左上和右下之和减去另外两角，得到 334 − 410 = **−76**。把两个差值各乘以中心亮度。空白的中心点贡献自然为零。八点序列的第二个傅里叶谐波恰好同时给出这两个差值。
2. **保留位置。** 用墨迹重心、倾斜和宽高校正坐标，让不同写法的对应笔画尽量落在一起。每个点给 3 列 × 5 行的各个位置贡献两个数，距离越近，权重越大。去掉正中和右下角两个位置，剩下 13 个横竖差和 13 个斜向差。这里删的是汇总位置，原图的像素仍然参与计算。
3. **计算得分。** 底部中间那一格汇总了许多点，横竖差约为 **+663,808**。对 8 来说，这一项的开关为 1，对 9 则为 0。保持其余 25 个数不变，重算全部十类的分数，前两名正好对调。

| 同一张图 | 8 的得分 | 9 的得分 | 判为 |
|---|---:|---:|---:|
| 暂时把这一项置零 | 2,348,796 | 2,595,100 | 9 |
| 加回这一项 | 3,012,604 | 2,595,100 | **8** |

分数经过四舍五入，只用于比较大小。这个例子在固定模型之后选取。把同一项从验证集全部 10,000 张图里拿掉，原本答对的 319 张变错，答错的 34 张变对，净少答对 285 张。

## 46 字节里有什么

| 内容 | 位数 |
|---|---:|
| 10 个数字各 26 个二值权重 | 260 |
| 指令和操作数，含采样半径、频率、网格和删除位置 | 104 |
| 对齐到整字节 | 4 |
| **合计** | **368 位 = 46 字节** |

为这次实验设计了 [Raster4](RASTER4.md)，一门操作二维数值数组的栈式小语言。[程序](ring46.r4)只有 46 字节，另有 **4,580 字节**的 [Python 解释器](raster.py)，两份文件合计 **4,626 字节**，运行还需要 Python 和 NumPy。解释器执行坐标变换、环形采样、傅里叶变换和空间汇总等指令，不含训练权重、数字模板或固定分类器。语言设计本身体现了对图像任务的先验。

[榜单规则](https://github.com/paperpaper886/mnist-byte-golf-bench#rules)单独计算程序文件。自定义语言需要维护者人工复核，以下均为本地测量。

## 启发式学习与权重优化

**横和竖需要各占一个数吗？** 早期实验把「横比竖强多少」和「竖比横强多少」分开记录。以上面的像素为例，这样会得到 `(495, 0)`。Ring46 只保留一个带符号的数 `+495`。把同样的规则用于两条对角线，每个位置就只需两个数。代价是同一区域内的横向和纵向响应可能相互抵消。

我们和编程智能体根据验证集表现与程序大小，反复改写采样、方向比较和空间汇总的代码。这就是我们在设计表征时采用的[启发式学习](https://trinkle23897.github.io/learning-beyond-gradients/#zh)思路。最终选定的程序在 13 个位置提取 26 个数。

**哪些数该计入 8 的得分？** 表征固定后，[训练脚本](train.py)用带标签的样本拟合 260 个二值权重。它从随机权重开始，用梯度把连续权重逐渐推向 0 或 1，再将它们二值化。[离散搜索](search.py)会重组候选解、翻转比特，并利用[梯度和曲率](optimization.py)估计改动的代价，指导[模拟退火](quench.cpp)。推理时直接读取程序中存好的权重。

## 训练和选择

[局部傅里叶特征用于手写数字识别](https://ijece.iaescore.com/index.php/IJECE/article/view/33638)已有相关研究。这里通过读取八个邻点的二阶谐波，同时计算两组方向差。

- [训练脚本](train.py)只读取 MNIST 训练集。[权重搜索器](search.py)在前 50,000 张图上拟合权重，使用种子 312 和 550 轮搜索。模型不读取其他参赛程序、预训练参数或教师预测。
- 后 10,000 张反复用于参数和大小选择。三个候选分别用了 44、46、47 字节，验证集答对 9,536、9,585、9,595 张。取其中达到 95.4% 验证目标的最短版本。不同候选的几何参数和搜索过程也有差异。
- 先固定这一份程序，再运行 MNIST 测试集。项目早期版本已有公开测试结果。以下验证分数包含选型影响。

| [固定权重的对照](controls.txt) | 验证集准确率 |
|---|---:|
| 完整模型 | **95.85%** |
| 只把底部中间的横竖差置零 | 93.00% |
| 关闭倾斜校正 | 91.26% |
| 去掉全部斜向差 | 88.25% |
| 去掉全部横竖差 | 59.07% |

每次只改一项，均未重新训练。对照反映这组固定权重依赖哪些信息。

## 测试和限制

| 数据 | 正确 / 总数 | 准确率 |
|---|---:|---:|
| MNIST 测试集 | 9,574 / 10,000 | **95.74%** |
| QMNIST 额外样本 | 47,674 / 50,000 | 95.348% |
| 测试集向上下左右各平移一像素 | 38,296 / 40,000 | 95.74% |
| MNIST-C 的 15 种扰动 | 113,845 / 150,000 | 75.8967% |

对背景变化尤其敏感。改变亮度时为 50.32%，条纹遮挡为 32.15%，雾化为 27.86%。给邻点统一加一个常数时，局部差值可以抵消这个常数，但中心亮度、重心和空间权重都可能变动。

[逐张评测](verify.py)把解释器输出和[直接加减实现](model.py)互相核对。含训练集共 310,000 次预测全部一致，没有最高分并列。全黑图的十个得分均为零，按规则会返回 0。

## 复现

在仓库根目录运行。若本地已安装 Python 3.12 和 NumPy 2.5.5，可直接识别单张图片。`image.npy` 应保存一张 28 × 28 的 `uint8` 灰度图，像素值从 0 到 255，黑底白字。

```sh
python research/ring/raster.py research/ring/ring46.r4 image.npy
```

批量复测使用 `uv`。前两条命令分别执行离线测试和固定权重的对照实验。第三条评测 MNIST、额外的 QMNIST 样本和四个方向的平移。[数据加载器](../../data.py)在首次使用时下载并校验数据。

```sh
uv run --python 3.12 --with-requirements requirements.txt -m unittest research.ring.test_ring
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.controls
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify --extra
```

<details>
<summary>评测 MNIST-C 的 15 种扰动</summary>

从 [Zenodo](https://zenodo.org/records/3239543) 下载压缩包。评测跳过原图组。

```sh
mkdir -p .cache
curl -fL 'https://zenodo.org/records/3239543/files/mnist_c.zip?download=1' -o .cache/mnist_c.zip
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.verify --mnist-c .cache/mnist_c.zip
```

</details>

<details>
<summary>重新训练并逐字节比对</summary>

训练需要 C++17 编译器。使用种子 312 和 550 轮搜索，在 Apple 芯片和 Python 3.12.16 上复现了相同的 46 字节。浮点库或编译器设置变化可能改变搜索结果。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --python 3.12 --with-requirements requirements.txt -m research.ring.train
cmp .cache/retrained/ring46.r4 research/ring/ring46.r4
```

</details>

<details>
<summary>重新生成中英文动画</summary>

中文版需要苹方或 Noto Sans CJK 字体。

```sh
uv run --python 3.12 --with-requirements requirements.txt --with Pillow==12.3.0 -m research.ring.render
```

</details>

动画取材于 Yann LeCun、Corinna Cortes 和 Christopher J. C. Burges 的 [MNIST](https://yann.lecun.com/exdb/mnist/)，对原始像素放大、着色并标注。动画按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 提供。
