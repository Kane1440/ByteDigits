"""Raster4. A stack interpreter for scalar fields, coordinates and vectors.

Run a bytecode file on one array with python raster.py program.r4 input.npy
No modules from the training or evaluation environment are loaded.
"""

from pathlib import Path
import sys

import numpy as np


def circle(radius):
    """Clockwise integer points at a fixed Manhattan distance from the origin."""
    if radius == 0:
        raise ValueError("Empty sampling path")
    for side in range(4):
        for i in range(radius):
            x, y = radius - i, i
            for _ in range(side):
                x, y = -y, x
            yield x, y


def shift(field, x, y):
    """At each location return the sample at offset (x,y), with a zero exterior."""
    h, w = field.shape[:2]
    out = np.zeros_like(field)
    if abs(x) < w and abs(y) < h:
        out[max(-y, 0) : h - max(y, 0), max(-x, 0) : w - max(x, 0)] = field[
            max(y, 0) : h - max(-y, 0), max(x, 0) : w - max(-x, 0)
        ]
    return out


def run(program, image):
    """Execute a program on one nonempty 2-D array, returning the top of the stack."""
    src = np.asarray(image, dtype=float)
    if not src.size or src.ndim != 2:
        raise ValueError("Expected a nonempty matrix")
    h, w = src.shape
    stack = [src[..., None]]
    y, x = np.indices(src.shape, dtype=float)
    mass = np.abs(src)
    total = mass.sum()
    if total:
        mass /= total

    def mean(a):
        return np.sum(mass * a)

    def grid(axis, size, gain, beta):
        if not size:
            raise ValueError("Empty grid")
        t = axis[..., None] * (gain / 4) + (size - 1) / 2
        return np.exp(-(beta / 4) * (t - np.arange(size)) ** 2)

    code = program.hex()
    pc = 0

    def read():
        nonlocal pc
        if pc == len(code):
            raise ValueError("Missing operand")
        pc += 1
        return int(code[pc - 1], 16)

    while pc < len(code):
        op = read()
        if op == 0:  # NOP
            continue
        if op == 1:  # DUP
            stack.append(stack[-1])
        elif op in (2, 3, 4):
            b = stack.pop()
            stack[-1] = (np.add, np.subtract, np.multiply)[op - 2](stack[-1], b)
        elif op == 5:  # CENTER
            x, y = x - mean(x), y - mean(y)
        elif op == 6:  # SHEAR
            strength = read() / 8
            yy = mean(y * y)
            if yy:
                x = x - y * (strength * mean(x * y) / yy)
        elif op == 7:  # RMS
            floor = read() / 8
            x = x / (np.sqrt(mean(x * x)) + floor or 1)
            y = y / (np.sqrt(mean(y * y)) + floor or 1)
        elif op == 8:  # RING
            a = stack.pop()
            if a.ndim != 3:
                raise ValueError("Expected an image field")
            stack.append(np.stack([shift(a, u, v) for u, v in circle(read())], axis=-1))
        elif op == 9:  # MODE, positive Fourier exponent along the last axis
            a = stack.pop()
            stack.append(np.fft.ifft(a, axis=-1)[..., read()] * a.shape[-1])
        elif op == 10:  # SPLAT
            nx, ny, gx, gy, beta = read(), read(), read(), read(), read()
            a = stack.pop()
            if a.ndim != 3 or a.shape[:2] != (h, w):
                raise ValueError("Expected a field over the original coordinates")
            u, v = grid(x, nx, gx, beta), grid(y, ny, gy, beta)
            q = np.einsum("ijk,ijr,ijs->rsk", a, v, u, optimize=True)
            stack.append(q.reshape(ny * nx, -1))
        elif op == 11:  # DELETE
            stack[-1] = np.delete(stack[-1], read(), axis=0)
        elif op == 12:  # PLANES
            a = stack.pop().ravel()
            stack.append(np.r_[a.real, a.imag] if np.iscomplexobj(a) else a)
        elif op == 13:  # BITS, a binary matrix literal sized to the top operand
            rows = read()
            cols = stack[-1].size
            if not rows or not cols:
                raise ValueError("Empty matrix")
            bits = "".join(f"{read():04b}" for _ in range((rows * cols + 3) // 4))
            if "1" in bits[rows * cols :]:
                raise ValueError("Nonzero matrix padding")
            stack.append(
                np.fromiter(bits[: rows * cols], dtype=float).reshape(rows, cols)
            )
        elif op == 14:  # DOT
            b = stack.pop()
            stack[-1] = b @ stack[-1]
        elif op == 15:  # MAXINDEX
            stack[-1] = np.argmax(stack[-1])
    return stack[-1]


if __name__ == "__main__":
    print(run(Path(sys.argv[1]).read_bytes(), np.load(sys.argv[2], allow_pickle=False)))
