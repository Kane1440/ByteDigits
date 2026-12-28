"""Short synthesized interface sounds, with no samples or music."""

import wave
import numpy as np


def effects(path, duration):
    rate = 48000
    rng = np.random.default_rng(147)
    audio = np.zeros((rate * duration, 2))

    def add(t, a, pan=0):
        left = int(t * rate)
        r = min(len(audio), left + len(a))
        if r > left:
            audio[left:r] += a[: r - left, None] * np.sqrt(
                [0.5 - pan * 0.5, 0.5 + pan * 0.5]
            )

    def noise(tau, amt, steps=10):
        noise = rng.standard_normal(round(tau * rate))
        s = np.cumsum(noise)
        return amt * (s[steps:] - s[:-steps]) / np.sqrt(steps)

    def button(t, amp, pan=0):
        v = noise(0.045, 1, rng.integers(4, 13))
        x = np.arange(len(v)) / rate
        v = (
            (
                v * 0.44
                + np.sin(2 * np.pi * (rng.uniform(530, 860) * x - 3000 * x * x)) * 0.55
            )
            * np.exp(-x * 168)
            * np.minimum(1, x * 2400)
        )
        add(t, v * amp, pan)

    def bump(t, amp):
        x = np.arange(int(0.24 * rate)) / rate
        add(
            t,
            amp
            * np.sin(2 * np.pi * (70 * x + 2.8 * (1 - np.exp(-x * 69))))
            * np.exp(-x * 22)
            * np.minimum(1, x * 600),
        )

    def swish(t):
        for i in [-1, 1]:
            v = noise(0.43, 1, 38)
            x = np.arange(len(v)) / rate
            add(
                t - 0.384,
                v
                * 0.053
                * np.exp(-(((x - 0.245 - i * 0.031) / 0.093) ** 2))
                * np.sin(x * np.pi / 0.43),
                i * 0.68,
            )
        bump(t - 0.075, 0.28)

    def confirm(t, amp):
        x = np.arange(int(0.16 * rate)) / rate
        a = np.sin(2 * np.pi * (1180 * x - 6 * (1 - np.exp(-75 * x)))) + 0.22 * np.sin(
            2 * np.pi * 2530 * x
        )
        add(t, a * amp * np.minimum(x * 400, 1) * np.exp(-x * 37), 0.24)

    bump(0.04, 0.32)
    for i in range(25):
        button(0.04 + i * 0.045, 0.073 if i % 4 else 0.14, (i % 7 - 3) * 0.12)
    button(1.65, 0.23)
    confirm(2.19, 0.076)
    for t in (4, 10.8, 15.4, 20):
        swish(t)
    for j in range(6):
        t = 4.15 + j * 1.08
        button(t, 0.26, -0.38)
        button(t + 0.074, 0.12, -0.02)
        confirm(t + 0.223, 0.104)
        bump(t + 0.236, 0.15)
    for j in range(1, 92):
        button(
            11.04 + 3 * np.arccos(1 - 2 * j / 92) / np.pi,
            0.09 + 0.025 * rng.random(),
            rng.uniform(-0.46, 0.46),
        )
    bump(14.04, 0.29)
    confirm(14.06, 0.094)
    for j in range(10):
        button(15.42 + j * 0.055, 0.097, (j - 5) * 0.09)
    bump(15.62, 0.3)
    for t in (16.03, 16.21):
        button(t, 0.19)
    bump(16.7, 0.31)
    confirm(16.75, 0.13)
    audio[-1800:] *= np.linspace(1, 0, 1800)[:, None]
    audio = np.tanh(audio * 1.7)
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes((audio * 28500).astype("<i2").tobytes())
