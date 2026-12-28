# ByteDigits motion demo

The silent 8-second loop shows one correctly classified MNIST example for each digit. The 87 cells show the signed projection coefficients consumed by the classifier, scaled independently for each example. The input images, coefficients and predictions come from `entries/j147.jelly` via the batched verifier.

The 20-second cut includes synthesized interface sounds. Its six examples come from the 88 cases corrected relative to the 128-byte Solstice entry. The test grid then shows the complete split in dataset order. One cell represents one prediction. The comparison includes all 52 regressions. The net improvement was 36 out of 10,000. As documented in [the experiments](../EXPERIMENTS.md), public scores informed model selection.

## Render on macOS

Run from the repository root on a Mac with Helvetica Neue, Menlo and PingFang SC installed. The first step uses the same packages as the Jelly verifier. The renderer uses Pillow, NumPy and the FFmpeg executable provided by imageio-ffmpeg.

```sh
work=$(mktemp -d)
uv run --python 3.12 --with-requirements requirements-jelly.txt python promo/prepare.py "$work/film.npz"
for lang in en zh; do
    for cut in full loop gif; do
        uv run --python 3.14 --with Pillow==12.3.0 --with numpy==2.4.6 --with imageio-ffmpeg==0.8.2 python promo/render.py "$work/film.npz" ../ByteDigits-promo "$lang" "$cut"
    done
done
```

The renderer writes 1080 × 1080 H.264 MP4 files at 30 fps and a PNG cover for each cut. The gif option writes the 8-second README loop at 800 × 800 with a shared palette. The files in [media](media/) are the two localized GIFs and the full-length MP4s. Raw MNIST images and local font files are excluded from Git.
