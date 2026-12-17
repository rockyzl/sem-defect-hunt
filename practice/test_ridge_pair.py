import json
import math
import unittest

import numpy as np

if __package__:
    from .ridge_pair import estimate
else:
    from ridge_pair import estimate


def pillar(width=38, outer=True):
    y, x = np.indices((440, 460))
    d = np.hypot(y - 217.8, x - 233.4) - 104
    # A wide inner peak and a narrow outer peak displace the slope extrema.
    signal = 45 + 95 * np.exp(-.5 * (d / 6)**2)
    if outer:
        signal += 38 * np.exp(-.5 * ((d - width) / 3)**2)
    return signal + np.random.default_rng(246).normal(0, 6, x.shape)


class TestRidgePair(unittest.TestCase):
    def test_peak_spacing_and_units(self):
        for width, pitch in [(21, .0012), (38, .0015), (71, .001)]:
            with self.subTest(width=width, pitch=pitch):
                result = estimate(pillar(width), pitch)
                json.dumps(result, allow_nan=False)
                self.assertTrue(result["ready"])
                self.assertAlmostEqual(result["angle_rad"], math.atan(width * pitch / .6),
                                       delta=.002)
                self.assertGreaterEqual(result["diagnostics"]["n_sectors"], 12)

    def test_abstain_without_two_resolved_rims(self):
        images = [np.zeros((128, 128)), pillar(outer=False), pillar(5), pillar()[:275],
                  np.hstack([pillar(), pillar()])]
        for i, image in enumerate(images):
            with self.subTest(case=i):
                result = estimate(image, .001)
                self.assertFalse(result["ready"])
                self.assertIsNone(result["angle_rad"])
                json.dumps(result, allow_nan=False)

    def test_inconsistent_sectors(self):
        image = pillar(35)
        image[:218] = pillar(65)[:218]
        result = estimate(image, .001)
        self.assertFalse(result["ready"])
        self.assertEqual(result["diagnostics"]["reason"], "inconsistent ridge locations")

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            estimate(np.zeros((8, 8, 3)), .001)
        for pitch in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                estimate(np.ones((8, 8)), pitch)


if __name__ == "__main__":
    unittest.main()
