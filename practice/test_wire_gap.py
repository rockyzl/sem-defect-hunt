"""Deterministic synthetic stripe tests, independent of saved survey frames."""
import unittest

import numpy as np

from wire_gap import candidates


def stripes(*gaps, noise=0):
    """Five-pixel wires with centers at x = 2, 14, 26, ... at 0.2 µm/px."""
    a = np.full((144, 240), 50.)
    a[:, np.arange(240) % 12 < 5] = 175
    for col, row, length, drop in gaps:
        a[row:row+length, col-2:col+3] -= drop
    if noise:
        a += np.random.default_rng(8).normal(0, noise, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


class WireGap(unittest.TestCase):
    def test_noisy_short_breaks(self):
        for length in range(1, 5):
            with self.subTest(length=length):
                a = stripes((38, 85, length, 125), noise=5)
                first, second = candidates(a, .2, n=2)
                x, y = first['image_xy']
                self.assertEqual(x, 38)
                self.assertIn(y, range(85, 85+length))
                self.assertGreater(first['robust_z'], 3*second['robust_z'])
                self.assertEqual(candidates(a.astype(np.uint16)*256, .2, n=1), [first])

    def test_another_pitch(self):
        # Same wire width in µm, sampled at seven pixels per wire.
        a = np.full((116, 320), 55, np.uint8)
        a[:, np.arange(320) % 16 < 7] = 155
        a[75, 160:167] = 55
        peak, = candidates(a, .15)
        self.assertEqual(peak['image_xy'], [163, 75])

    def test_regions_keep_original_coordinates_and_half_open_bounds(self):
        a = stripes((38, 85, 1, 85), (182, 39, 1, 115), (182, 95, 1, 100))
        self.assertEqual([p['image_xy'] for p in candidates(a, .2)],
                         [[182, 39], [182, 95], [38, 85]])
        left, = candidates(a, .2, x_fraction=(0., .5))
        self.assertEqual(left['image_xy'], [38, 85])
        upper, = candidates(a, .2, bounds_px=(120, 39, 235, 95))
        self.assertEqual(upper['image_xy'], [182, 39])
        self.assertFalse(candidates(a, .2, bounds_px=(39, 20, 182, 120)))

    def test_intact_wires_and_ends(self):
        self.assertFalse(candidates(stripes(), .2))
        a = stripes()
        a[:68, 36:41] = 50
        self.assertFalse(candidates(a, .2))

    def test_scan_artifacts(self):
        a = stripes((38, 85, 1, 125), (110, 85, 1, 125), (182, 85, 1, 125))
        a[65:68] -= 40
        self.assertFalse(candidates(a, .2))
        # A local dark streak spreads off the wire. Rank the weaker, isolated
        # gap ahead of it, and collapse any plateau to a single peak.
        b = stripes((182, 95, 3, 30))
        b[65:68, 29:48] -= 40
        first, second = candidates(b, .2)
        self.assertEqual(first['image_xy'][0], 182)
        self.assertGreater(first['robust_z'], second['robust_z'])

    def test_no_context_or_no_contrast(self):
        a = stripes((38, 3, 2, 125), (2, 58, 1, 125), (110, 142, 2, 125))
        for image in (a, a[:16], a[:, :12], np.zeros_like(a)):
            self.assertFalse(candidates(image, .2))

    def test_invalid_image_pitch_and_regions(self):
        a = stripes()
        for image in (a.astype(float), a[..., None]):
            with self.assertRaises(ValueError):
                candidates(image, .2)
        for pitch in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                candidates(a, pitch)
        for options in (dict(x_fraction=(.6, .4)), dict(x_fraction=(-.1, .9)),
                        dict(bounds_px=(0, 0, 241, 20)), dict(bounds_px=(1, 0, 2.5, 2)),
                        dict(x_fraction=(0, 1), bounds_px=(0, 0, 20, 20)), dict(n=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                candidates(a, .2, **options)


if __name__ == '__main__':
    unittest.main()
