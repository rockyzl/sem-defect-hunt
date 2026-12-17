import json
import math
import unittest

import numpy as np
from scipy import ndimage

from taper import estimate


def array_frame(widths=(50,) * 4, rim=True, blur=1.2):
    """Vary top radius and pitch between centers. Add a misleading bright band."""
    rng = np.random.default_rng(14)
    y, x = np.indices((464, 488))
    image = np.full(x.shape, 3000.)
    centers = [(114, 125), (116, 356), (346, 131), (339, 360)]
    for (cy, cx), radius, width in zip(centers, [31, 37, 28, 34], widths):
        d = np.hypot(y - cy, x - cx) - radius
        wall = (d >= 0) & (d < width)
        band = 9000 * np.exp(-.5 * ((d - 15) / 2)**2)
        if rim:
            signal = 20000 * (1 - .75 * d / width)
            signal += 8000 * np.exp(-.5 * ((d - width + 2) / 2)**2)
        else:
            signal = 20000 * np.exp(-d / 20)
        image += (signal + band) * wall
    noisy = ndimage.gaussian_filter(image, blur) + rng.normal(0, 1800, image.shape)
    return np.clip(noisy, 0, 65535).astype(np.uint16)


class TestTaper(unittest.TestCase):
    def test_angle_uses_last_rim_and_radius_difference(self):
        for width, pitch in [(30, .0017), (48, .0024), (62, .002)]:
            with self.subTest(width=width, pitch=pitch):
                image = array_frame((width,) * 4)
                result = estimate(image, pitch)
                json.dumps(result, allow_nan=False)
                self.assertTrue(result["ready"])
                expected = math.atan(width * pitch / .6)
                self.assertAlmostEqual(result["angle_rad"], expected, delta=.02 * expected)
                diagnostics = result["diagnostics"]
                self.assertEqual(diagnostics["n_pillars"], 4)
                self.assertLess(diagnostics["pillar_mad_rad"], .005)
                for pillar in diagnostics["pillars"]:
                    self.assertGreaterEqual(pillar["sectors"], 12)
                    self.assertAlmostEqual(pillar["radial_diff_um"], width * pitch, delta=.003)

    def test_gain_rotation_and_pixel_units(self):
        image = array_frame()
        reference = estimate(image, .002)["angle_rad"]
        rotated = estimate(np.rot90(image.astype(float) / 256 + 42), .003)
        self.assertTrue(rotated["ready"])
        self.assertAlmostEqual(math.tan(rotated["angle_rad"]), math.tan(reference) * 1.5,
                               delta=.002)

    def test_insufficient_evidence(self):
        frames = [np.zeros((200, 250)), np.random.default_rng(1).normal(size=(256, 320)),
                  array_frame()[:220], array_frame(rim=False), array_frame(blur=6)]
        for i, frame in enumerate(frames):
            with self.subTest(case=i):
                result = estimate(frame, .002)
                self.assertFalse(result["ready"])
                self.assertIsNone(result["angle_rad"])
                json.dumps(result, allow_nan=False)

    def test_incompatible_pillars(self):
        result = estimate(array_frame((50, 36, 36, 50)), .002)
        self.assertFalse(result["ready"])
        self.assertIsNone(result["angle_rad"])
        self.assertEqual(result["diagnostics"]["reason"], "inconsistent pillar angles")

    def test_invalid_inputs(self):
        for pitch in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                estimate(np.zeros((50, 50)), pitch)
        for frame in [np.array([]), np.empty((0, 10)), np.zeros((8, 8, 3)), [[np.nan]]]:
            with self.assertRaises(ValueError):
                estimate(frame, .002)


if __name__ == "__main__":
    unittest.main()
