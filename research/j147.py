"""Vectorized check of the archived 147-byte entry."""

import math
import jelly
import numpy as np

PREFIX = "14ŒRḋḋ⁸×ʋ:"
MIDDLE = '⁸ṙ"+ƝZ+ƝµḊ_,IŒċP€µ⁹×þ6÷11ÆSḋþµ⁺Zµ“'
SUFFIX = "‘*þ⁵ÆSḋFM’"


def unpack(raw):
    text = "".join(jelly.code_page[c] for c in raw)
    prefix = PREFIX + "FS$:38" + MIDDLE
    if len(raw) != 147 or not text.startswith(prefix) or not text.endswith(SUFFIX):
        raise ValueError("Unexpected j147 program")
    codes = np.array(
        [jelly.code_page.index(c) for c in text[len(prefix) : -len(SUFFIX)]]
    )
    if len(codes) != 87 or np.any(codes >= 250):
        raise ValueError("Invalid j147 weight codes")
    return sine_weights()[codes]


def sine_weights():
    # Use exact integer powers up to the call to sin, as in Jelly.
    return np.array([[math.sin(i**k) for k in range(1, 11)] for i in range(250)])


def features(images):
    x = images.astype(np.int64)
    axis = np.arange(-14, 15)
    moment = axis[:28] @ x @ axis[:28]
    denominator = 38 * x.sum((1, 2))[:, None]
    shifts = moment[:, None] * axis // denominator
    rows = np.take_along_axis(x, (np.arange(28) + shifts[:, :28, None]) % 28, axis=2)
    # Jelly pairs a 29-element shift vector with 28 rows and retains the tail.
    t = np.concatenate(
        (rows[:, :-1] + rows[:, 1:], rows[:, -1:] + shifts[:, -1:, None]), axis=1
    ).transpose(0, 2, 1)
    t = t[:, :-1] + t[:, 1:]
    gx = np.concatenate((np.diff(t, axis=1), t[:, -1:]), axis=1)
    gy = np.diff(t, axis=2)
    cross = np.concatenate((gx[:, :, :-1] * gy, gx[:, :, -1:]), axis=2)
    maps = np.stack((gx * gx, cross, np.pad(gy * gy, ((0, 0), (0, 0), (0, 1)))), axis=1)
    basis = np.sin(np.arange(1, 7)[:, None] * np.arange(1, 29) / 11)
    z = basis[:, :27] @ maps @ basis.T
    return z.transpose(0, 2, 1, 3).reshape(len(images), 108)


def batched(x):
    return np.concatenate([features(x[i : i + 250]) for i in range(0, len(x), 250)])
