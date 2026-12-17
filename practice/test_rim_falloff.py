import json
import math
import unittest

import numpy as np
from scipy.special import expit

if __package__:
    from .rim_falloff import measure
else:
    from rim_falloff import measure


def sample(width_nm=55, pitch=.001):
    size = round(.48 / pitch)
    y, x = np.indices((size, size))
    distance = (np.hypot(x - .505 * size, y - .493 * size) * pitch - .110) * 1000
    # The strongest negative slope is on the inside of the wall.
    rim = 78 * np.exp(-.5 * (distance / 6)**2)
    wall = 32 * expit((distance + 9) / 2) * expit((width_nm - distance) / 2)
    return 65 + rim + wall + np.random.default_rng(42).normal(0, 3, x.shape)


class RimFalloff(unittest.TestCase):
    def test_diffuse_wall_over_scales(self):
        for pitch in (.0008, .001, .0013):
            with self.subTest(pitch=pitch):
                read = measure(sample(pitch=pitch), pitch)
                self.assertGreaterEqual(read['n_sectors'], 12)
                self.assertAlmostEqual(read['angle_rad'], math.atan(.055 / .6), delta=.003)
                json.dumps(read, allow_nan=False)

    def test_insufficient_support(self):
        frame = sample()
        for im in [np.zeros((48, 48)), frame[:265], np.hstack([frame, frame])]:
            self.assertIsNone(measure(im, .001)['angle_rad'])
        self.assertIsNone(measure(frame, .1)['angle_rad'])

    def test_asymmetry(self):
        frame = sample(35)
        frame[:239] = sample(75)[:239]
        self.assertIsNone(measure(frame, .001)['angle_rad'])

    def test_invalid(self):
        for image, pitch in [(np.ones((5, 5, 3)), 1.), (np.empty((0, 0)), 1.),
                             ([[np.nan]], .001), ([[3]], -1), ([[3]], np.nan)]:
            with self.assertRaises(ValueError):
                measure(image, pitch)


if __name__ == '__main__':
    unittest.main()
