import math
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from corner_optics import alignment_center, corner_height, estimate_stig, gun_center


class CornerTests(unittest.TestCase):
    def test_transmission(self):
        target = np.array([.23, -.17, -.20, .1])
        controls = np.vstack((np.zeros(4), np.eye(4) * .15))
        t = np.exp(-((controls-target)**2 @ [50/3, 50/3, 10, 10]))
        np.testing.assert_allclose(list(gun_center(t).values()), target)

    def test_alignment(self):
        pts = np.array([[0, 0], [.45, 0], [0, .45], [-.45, 0]])
        amplitudes = 32 * np.linalg.norm(pts - [.13, -.27], axis=1)
        self.assertEqual(alignment_center(amplitudes), (.13, -.27))

    def test_tilt(self):
        a = np.zeros((768, 1024))
        a[154:, :512] = 65
        self.assertAlmostEqual(corner_height(a, .2), 92., delta=.25)

    def test_stig_direction(self):
        a = np.zeros((768, 1024))
        a[384:, :512] = 200
        frames = [gaussian_filter(a, k) for k in (3, 1.4, 6, 5.5, 2)]
        result = estimate_stig(frames)
        self.assertGreater(result['stigX'], 0)
        self.assertLess(result['stigY'], 0)

    def test_invalid(self):
        a = np.ones((768, 1024))
        for fn, args in [(gun_center, [[0] * 5]), (gun_center, [[math.nan] * 5]),
                         (alignment_center, [[1] * 4]), (corner_height, [a, .2]),
                         (estimate_stig, [[a] * 5])]:
            with self.assertRaises(ValueError):
                fn(*args)
