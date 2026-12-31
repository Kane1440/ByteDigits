"""Small deterministic checks. No data downloads required."""

import unittest

import jelly
import numpy as np
from research import j147
from research.diagonal import ROOT, PREFIX, extract, layout, predict, program, unpack
from verify_jelly import check


class DiagonalTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(314).integers(
            0, 256, (8, 28, 28), dtype=np.uint8
        )

    def test_stencil(self):
        # Check all 50 channels, not just the winning digit, including zero cells.
        for img in [
            self.x[0],
            np.eye(28, dtype="B") * 255,
            np.zeros((28, 28), dtype="B"),
        ]:
            measured = np.array(jelly.jelly_eval(PREFIX[:-2], [img.tolist()])).ravel()
            np.testing.assert_allclose(
                extract(img[None])[0], measured, rtol=1e-10, atol=1e-6
            )

    def test_shared_frequencies(self):
        larger = extract(self.x, width=6).reshape(len(self.x), 6, 6, 2)
        shared = larger[:, :5, :5].reshape(len(self.x), 50)
        np.testing.assert_allclose(shared, extract(self.x), rtol=1e-10, atol=1e-6)
        np.testing.assert_array_equal(layout(302).sum(0), [31, 31] + [30] * 8)

    def test_pack_and_answer(self):
        size, bits = 81, 302
        raw = (ROOT / "entries" / f"diagonal{size}.jelly").read_bytes()
        self.assertEqual(len(raw), size)
        weights = unpack(raw)
        self.assertEqual(program(weights, bits), raw)
        self.assertEqual(layout(bits).sum(), bits)
        check(raw, self.x, predict(extract(self.x), weights), 1)
        self.assertEqual(
            predict(extract(np.zeros_like(self.x)), weights).tolist(),
            [255] * len(self.x),
        )

    def test_invalid_encoding(self):
        raw = (ROOT / "entries/diagonal81.jelly").read_bytes()
        for value in (127, 250, 255):
            with self.assertRaises(ValueError):
                unpack(raw[: len(PREFIX)] + bytes([value]) + raw[len(PREFIX) + 1 :])

    def test_j147(self):
        raw = (ROOT / "entries/j147.jelly").read_bytes()
        expected = (ROOT / "entries/j147.utf8.txt").read_text().rstrip("\n")
        self.assertEqual("".join(jelly.code_page[c] for c in raw), expected)
        weights = j147.unpack(raw)
        check(raw, self.x, predict(j147.batched(self.x), weights), 1)

    def test_scaling(self):
        # The square root followed by a quadratic orientation maps a positive
        # contrast multiplier into the same common multiplier on every logit.
        np.testing.assert_allclose(
            extract(self.x.astype(float) * 0.4),
            0.4 * extract(self.x),
            rtol=1e-9,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
