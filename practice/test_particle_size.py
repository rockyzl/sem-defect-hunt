"""Offline tests for particle diameter and unsuitable survey frames."""
import json
import unittest

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .particle_size import measure, radial_check
else:
    from particle_size import measure, radial_check


def particle(radius=56., x=198.4, y=139.7, rim=False, stretch=1.):
    v, u = np.indices((288, 384))
    distance = np.hypot((u-x) / stretch, v-y)
    mask = distance <= radius
    if rim:
        mask &= distance >= radius - 8
    a = 45. + 115 * ndi.gaussian_filter(mask.astype(float), 1.2)
    a += np.random.default_rng(39).normal(0, 6, a.shape)
    return a.astype(np.uint8)


class ParticleSize(unittest.TestCase):
    def test_disk_and_rim(self):
        for rim in (False, True):
            for radius in (38, 56, 85):
                with self.subTest(rim=rim, radius=radius):
                    a = particle(radius=radius, rim=rim)
                    result = measure(a, .025)
                    self.assertAlmostEqual(result['diameter_um'], 2*radius*.025, delta=.025)
                    self.assertAlmostEqual(result['diameter_m'], result['diameter_um']*1e-6)
                    self.assertGreater(result['valid_rays'], 240)
                    np.testing.assert_allclose(result['center_xy'], [198.4, 139.7], atol=.35)
                    self.assertEqual(measure(a.astype(np.uint16)*256, .025), result)
                    json.dumps(result, allow_nan=False)

    def test_translation_and_calibration(self):
        a = particle(x=116, y=153)
        first, second = measure(a, .012), measure(a, .024)
        self.assertEqual(first['diameter_px'], second['diameter_px'])
        self.assertAlmostEqual(2 * first['diameter_um'], second['diameter_um'])
        np.testing.assert_allclose(first['center_xy'], [116, 153], atol=.25)

    def test_reject_clipped_small_multiple_and_elongated(self):
        pair = np.maximum(particle(x=98), particle(x=265))
        for a in (particle(x=26), particle(radius=7), pair,
                  particle(stretch=1.6), np.full_like(pair, 80)):
            with self.assertRaises(ValueError):
                measure(a, .02)

    def test_radial_check(self):
        disk = particle(radius=48., x=184, y=140)
        rim = particle(radius=60., x=182, y=139, rim=True)
        result = radial_check(disk, .025, rim, .020)
        self.assertLess(abs(result['mean_um'] - 2.4), .04)
        self.assertFalse(result['review'])
        for image in (rim[:20], np.zeros_like(rim)):
            with self.assertRaises(ValueError):
                radial_check(disk, .025, image, .02)

    def test_invalid_input(self):
        a = particle()
        for pitch in (0, -1, np.nan, np.inf, True, 'um'):
            with self.assertRaises(ValueError):
                measure(a, pitch)
        for bad in (a[:8], a[..., None], np.full(a.shape, np.nan)):
            with self.assertRaises(ValueError):
                measure(bad, .02)


if __name__ == '__main__':
    unittest.main()
