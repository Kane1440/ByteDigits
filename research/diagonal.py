"""The compact diagonal classifier. Its inputs are raw MNIST pixels, one digit per call."""

from pathlib import Path
import numpy as np
import jelly

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Z+Ɲ$8¡½æịƝZṠæị¥Ɲ²µ⁹×þ5÷⁵ÆSḋ€µ⁺Æiµ“"
SUFFIX = "’Bœs⁵ḋFM’"
BASIS = np.sin(np.arange(1, 7)[:, None] * np.arange(1, 24) / 10)


def extract(images, *, three_corners=False, width=5):
    """NumPy mirror of the Jelly front end, including the flattening order."""
    z = images.astype(np.float64)
    for _ in range(8):
        z = z.transpose(0, 2, 1)
        z = z[:, 1:] + z[:, :-1]
    z = np.sqrt(z)
    a, b, c, d = z[:, :-1, :-1], z[:, :-1, 1:], z[:, 1:, :-1], z[:, 1:, 1:]
    if three_corners:
        # Matched control. Extrapolate the fourth sample from the top and left edges.
        d = b + c - a
    # Jelly's complex(a+ic,b+id) mixes real and imaginary parts.
    # complex(conj(a+ic), b+id) = (a-d) + i(b-c).
    # Keep the multiplication order used to train the saved programs.
    cross = ((c - b) + 1j * (a - d)).transpose(0, 2, 1)
    tensor = -(cross**2)
    basis = BASIS[:width]
    return (basis @ tensor @ basis.T).copy().view(np.float64).reshape(len(z), -1)


def features(images, *, three_corners=False, width=5):
    return np.concatenate(
        [
            extract(images[i : i + 500], three_corners=three_corners, width=width)
            for i in range(0, len(images), 500)
        ]
    )


def layout(bits):
    # Jelly œs⁵ distributes the extra bits to the first classes.
    length = bits // 10 + (np.arange(10) < bits % 10)
    return np.arange(max(length))[:, None] < length


def pack(w, mask):
    """Class-major bits, then the bijective base-250 digits of the positive integer."""
    bits = w.T[mask.T].astype(int)
    if bits[0] != 1 or not np.isin(bits, [0, 1]).all():
        raise ValueError("Invalid binary head or missing leading one")
    z = int("".join(map(str, bits)), 2)
    out = bytearray()
    while z:
        z, q = divmod(z - 1, 250)
        out.append(q)
    return bytes(reversed(out))


def encode(text):
    return bytes(jelly.code_page.index(c) for c in text)


def program(w, bits):
    payload = pack(w, layout(bits))
    if 127 in payload:
        raise ValueError(
            "The benchmark interprets the paragraph character as a newline"
        )
    return encode(PREFIX) + payload + encode(SUFFIX)


def unpack(raw):
    if not raw.startswith(encode(PREFIX)) or not raw.endswith(encode(SUFFIX)):
        raise ValueError("Unexpected program")
    z = 0
    for code in raw[len(PREFIX) : -len(SUFFIX)]:
        if code >= 250 or code == 127:
            raise ValueError("Invalid payload byte")
        z = 250 * z + code + 1
    bits = bin(z)[2:]
    mask = layout(len(bits))
    w = np.zeros(mask.shape)
    w.T[mask.T] = list(map(int, bits))
    if program(w, len(bits)) != raw:
        raise ValueError("Noncanonical program")
    return w


def predict(z, w):
    q = z[:, : len(w)] @ w
    # Match the board's treatment of tied maxima.
    return np.where(
        (q == q.max(1, keepdims=True)).sum(1) == 1, q.argmax(1), 255
    ).astype("B")
