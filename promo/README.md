# ByteDigits 动画 / Animations

| 版本 | 中文 | English | 演示 |
|---|---|---|---|
| Ring46 | [GIF](../research/ring/Ring46-ZH.gif) | [GIF](../research/ring/Ring46-EN.gif) | 手写 8，底部一项方向差如何改变预测 |
| Diagonal81 | [GIF](media/Diagonal81-ZH.gif) | [GIF](media/Diagonal81-EN.gif) | 手写 8，5 × 5 投影和 302 个权重 |
| Diagonal82 | [GIF](media/Diagonal82-ZH.gif) | [GIF](media/Diagonal82-EN.gif) | 手写 2，6 × 6 投影和 310 个权重 |
| j147 | [GIF](media/ByteDigits-ZH-loop.gif) | [GIF](media/ByteDigits-EN-loop.gif) | 旧版数字识别流程 |

每次发布时同步生成中英文 GIF，用一张真实样本讲清这次的做法。将最新一组嵌入两份首页，历史动图保留在本页。

## Render Diagonal

Run from the repository root. The renderer checks the program hash and prediction against the recorded results and the original Jelly interpreter. Each frame uses the selected sample's actual measurements. Chinese labels require PingFang SC or Noto Sans CJK. Use `--lang EN` for English only, or `--preview --out .cache/preview` for four stills.

```sh
uv run --python 3.12 --with-requirements requirements.txt --with Pillow==12.3.0 python -m research.ring.render
uv run --python 3.12 --with-requirements requirements.txt --with Pillow==12.3.0 python promo/render_diagonal.py
```

For Diagonal82, retrieve its program and score record from Git history.

```sh
mkdir -p .cache
rev=f9b15f39d0c86a0caf110e0af0ac685d1bfb21fd
git show "$rev:entries/diagonal82.jelly" > .cache/diagonal82.jelly
git show "$rev:results/diagonal.txt" > .cache/diagonal82.txt
uv run --python 3.12 --with-requirements requirements.txt --with Pillow==12.3.0 python promo/render_diagonal.py --entry .cache/diagonal82.jelly --record .cache/diagonal82.txt
```
