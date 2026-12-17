"""Offline tests with synthetic BSE pads, leads, noise and dark fissures."""
import unittest

import numpy as np

if __package__:
    from .pad_crack import candidates
else:
    from pad_crack import candidates


def survey():
    a = np.full((180, 320), 60, np.uint8)
    for x in (20, 120, 220):
        a[70:130, x:x+60] = 210
    a[99:104, 80:120] = 200
    return a


def noisy(a, sigma=8):
    noise = np.random.default_rng(27).normal(0, sigma, a.shape)
    return np.clip(a + noise, 0, 255).astype(np.uint8)


class PadCrack(unittest.TestCase):
    def test_off_center_one_pixel_crack(self):
        a = survey()
        a[77:99, 160] = 60
        a = noisy(a)
        peak, = candidates(a, 1.2)
        self.assertEqual(peak['image_xy'], [160.5, 88.])
        self.assertEqual(peak['span_px'], 22)
        self.assertEqual(peak['width_px'], 1)
        self.assertEqual(candidates(a.astype(np.uint16)*256, 1.2), [peak])

    def test_diagonal_and_multiple_candidates(self):
        a = survey()
        y = np.arange(18)
        a[87+y, 150+y] = 60
        a[100, 240:250] = 120
        a = noisy(a)
        best, next_best = candidates(a, 1.2)
        self.assertEqual(best['image_xy'], [159., 96.])
        self.assertEqual(next_best['image_xy'], [245., 100.5])
        self.assertGreater(best['rank_score'], next_best['rank_score'])
        self.assertEqual(candidates(a, 1.2, n=1), [best])

    def test_reconnect_split_low_contrast_survey_crack(self):
        a = noisy(survey())
        a[80:100, 139:141] = 186
        a[80:88:4, 139] = 150
        # Two dark outliers alone cannot establish a weak line.
        self.assertFalse(candidates(a, 1.2))
        a[88:100:4, 139] = 150
        peak, = candidates(a, 1.2)
        self.assertEqual(peak['image_xy'], [140., 90.])
        self.assertEqual(peak['span_px'], 20.)
        self.assertEqual(peak['width_px'], 2.)

    def test_weak_segments_never_displace_a_first_pass_detection(self):
        a = noisy(survey())
        a[80:100, 139:141] = 186
        a[80:100:4, 139] = 150
        a[82:96, 240] = 60
        peak, = candidates(a, 1.2)
        self.assertEqual(peak['image_xy'][0], 240.5)

    def test_intermediate_view_of_two_pads(self):
        a = np.full((520, 512), 40, np.uint8)
        a[20:210, 165:355] = a[305:495, 165:355] = 160
        self.assertFalse(candidates(noisy(a, 22), .28))
        a[394:397, 195:295] = 65
        peak, = candidates(noisy(a, 22), .28)
        np.testing.assert_allclose(peak['image_xy'], [245., 395.5], atol=2)
        self.assertAlmostEqual(peak['span_px'], 100., delta=5.)

    def test_reject_borders_leads_and_spots(self):
        a = survey()
        a[80:113, 21] = 50
        a[101, 88:111] = 10
        a[80:90, 140:150] = 40
        self.assertFalse(candidates(noisy(a), 1.2))

    def test_midpoint_is_independent_of_end_width(self):
        a = np.full((256, 320), 160, np.uint8)
        a[50:100, 119:121] = 60
        a[100:200, 116:124] = 60
        peak, = candidates(noisy(a, 25), .1)
        np.testing.assert_allclose(peak['image_xy'], [120, 125], atol=2)
        self.assertAlmostEqual(peak['span_px'], 150, delta=3)
        ends = sorted(point[1] for point in peak['tips_xy'])
        np.testing.assert_allclose(ends, [50, 200], atol=4)

    def test_curve_follows_centerline(self):
        a = np.full((256, 320), 160, np.uint8)
        for y in range(48, 208):
            x = round(100 + 20*np.sin(np.pi*(y-48)/160))
            a[y, x-4:x+4] = 45
        peak, = candidates(noisy(a, 15), .1)
        np.testing.assert_allclose(peak['image_xy'], [120, 128], atol=2)

    def test_flat_or_clipped_zoom(self):
        a = np.full((256, 320), 160, np.uint8)
        for pitch in (1.2, .1):
            self.assertFalse(candidates(a, pitch))
        a[:150, 100:112] = 40
        self.assertFalse(candidates(noisy(a), .1))

    def test_invalid_input(self):
        a = survey()
        for pitch in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                candidates(a, pitch)
        for invalid in (a.astype(float), a[:, :, None]):
            with self.assertRaises(ValueError):
                candidates(invalid, 1.2)
        with self.assertRaises(ValueError):
            candidates(a, 1.2, n=0)


if __name__ == '__main__':
    unittest.main()
