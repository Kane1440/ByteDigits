# MNIST · Python 150 字节以内

推荐 m147.py。文件共 147 个 ASCII 字节，含换行、导入、权重和预测表达式，文件末尾没有换行。输入 X 为原始 28×28 的 uint8 灰度图，输出 p 为 0 到 9 的整数。Python、依赖库、输入和评测脚本不计入参赛文件。

| 文件 | 字节 | 官方测试集 | 依赖 |
|---|---:|---:|---|
| m145.py | 145 | 9534 / 10000 | NumPy、Matplotlib 的 PyLab |
| m146.py | 146 | 9534 / 10000 | 同上，控制字符改为可打印转义 |
| m147.py | 147 | 9538 / 10000 | 同上，除换行外全部可打印 |
| m149.py | 149 | 9534 / 10000 | 仅 NumPy |

## 复测

在此目录运行以下命令。首次会下载并校验 Keras 分发的标准 MNIST 数据。verify.py 按原始文件字节编译，每次只向模型传入一张图。search.py 用训练集比较四个候选指数。

```sh
uv run --python 3.12 --with numpy==2.5.5 --with matplotlib python verify.py
uv run --python 3.12 --with numpy==2.5.5 python search.py
```

## 思路和出处

沿用 [Miles Cranmer 的分类方法](https://x.com/MilesCranmer/status/2137236204248764563)、[Solstice 的 54 维版本](https://x.com/SolsticeEm73365/status/2137307196853739661) 和 [AjanRaj 的 143 字节基线](https://x.com/ajanraj25/status/2137349217542668606)。m147.py 保留 AjanRaj 的全部权重，先对像素做 0.8 次幂再求两次梯度，外层仍乘原图。幂变换相对提高暗笔画的权重。对同一万张测试图，基线答对 9531 张，改版纠正 22 张、另错 15 张，净增 7 张。

m145.py 将权重字符串第三个字节改为 7，并在变换前加回原图。m146.py 和 m149.py 与它的逐张预测一致。m145.py 和 m149.py 含 ASCII 控制字符，请按原始文件保存。

实验用训练集筛选候选参数，比较过多个候选在同一公开测试集上的分数。结果是本地复测成绩，尚无额外盲测或官方排名。
