"""Offline tests for Raster4 and the independent feature calculation."""

import unittest
from hashlib import sha256

import numpy as np

from research.ring import model, raster
from research.ring.verify import shifted


class RasterTest(unittest.TestCase):
    def test_ring_orientation(self):
        z = np.arange(77).reshape(7, 11)
        ring = raster.run(bytes.fromhex("82"), z)
        self.assertEqual(ring.shape, (7, 11, 1, 8))
        np.testing.assert_array_equal(ring[3, 5, 0], [40, 50, 60, 48, 36, 26, 16, 28])
        np.testing.assert_array_equal(ring[0, 0, 0], [2, 12, 22, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            raster.run(bytes.fromhex("81"), z)[0, 0, 0], [1, 11, 0, 0]
        )

    def test_two_differences(self):
        z = np.random.default_rng(5).integers(256, size=(9, 7))
        a = np.pad(z, 2)
        axis = a[2:-2, 4:] + a[2:-2, :-4] - a[4:, 2:-2] - a[:-4, 2:-2]
        tilt = a[3:-1, 3:-1] + a[1:-3, 1:-3] - a[1:-3, 3:-1] - a[3:-1, 1:-3]
        out = raster.run(bytes.fromhex("8292"), z)
        np.testing.assert_allclose(out[..., 0], axis + 1j * tilt, atol=1e-10)

    def test_other_programs(self):
        z = np.array([[1, 7], [4, 9]])
        # C D3 842 E F selects the largest of the first three entries.
        self.assertEqual(raster.run(bytes.fromhex("cd3842ef"), z), 1)
        np.testing.assert_array_equal(raster.run(bytes.fromhex("12"), z)[..., 0], z * 2)
        np.testing.assert_array_equal(raster.run(bytes.fromhex("13"), z), 0)
        np.testing.assert_array_equal(raster.run(bytes.fromhex("14"), z)[..., 0], z**2)
        self.assertEqual(raster.run(bytes.fromhex("a11000c0"), z)[0], 21)

    def test_bad_operands(self):
        for code in ("80", "a1", "cd1f", "cd", "d300"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                raster.run(bytes.fromhex(code), np.ones((1, 3)))

    def test_translation(self):
        x = np.zeros((1, 3, 5), dtype=np.uint8)
        x[0, 0, 1] = 1
        a, y = shifted(x, np.array([2]))
        np.testing.assert_array_equal(np.argwhere(a), [[0, 1, 1], [2, 0, 2], [3, 0, 0]])
        np.testing.assert_array_equal(y, [2] * 4)


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.raw = model.ENTRY.read_bytes()
        self.geometry = model.GEOMETRY
        self.w = self.geometry.unpack(self.raw)

    def test_exact_file(self):
        self.assertEqual(len(self.raw), 46)
        self.assertEqual(
            sha256(self.raw).hexdigest(),
            "6bbe9789a6f1f8293775e5d3f546c4be15c553c67fcfdc4f44f8f37dd36e8424",
        )
        self.assertEqual(self.w.shape, (26, 10))
        self.assertEqual(self.raw, self.geometry.assemble(self.w))
        for bad in (self.raw[:-2], self.raw + b"\n", b"\x00" + self.raw[1:]):
            with self.assertRaises(ValueError):
                self.geometry.unpack(bad)

    def test_roundtrip(self):
        for drop in [(), (7,), (7, 14), (12, 4, 7)]:
            g = model.Geometry(drop)
            for v in (0, 1):
                w = np.full((g.width, 10), v)
                np.testing.assert_array_equal(g.unpack(g.assemble(w)), w)
        with self.assertRaises(ValueError):
            self.geometry.assemble(self.w + 1)

    def test_features_and_scores(self):
        rng = np.random.default_rng(46)
        for size in [(1, 1), (7, 12), (28, 28)]:
            batch = rng.integers(0, 256, size=(7, *size), dtype=np.uint8)
            batch[0] = 0
            batch[1, 1:] = 0
            features = self.geometry.features(batch)
            self.assertEqual(raster.run(self.raw, batch[0]), 0)
            for im, f in zip(batch, features):
                prefix = bytes.fromhex(self.geometry.instructions())
                np.testing.assert_allclose(raster.run(prefix, im), f, atol=1e-8)
                np.testing.assert_allclose(
                    raster.run(self.raw[:-1], im), f @ self.w, atol=1e-8
                )
