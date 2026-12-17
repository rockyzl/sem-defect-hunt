"""Synthetic survey checks. No recorded images or instrument connection."""
import json
import unittest

import numpy as np
from PIL import Image

from strip_particle import rank, survey_spots


def stripes(period=8, gap=3, noise=4):
    frame = np.full((144, 180), 113.)
    frame[np.arange(len(frame)) % period < gap] = 42
    frame += np.random.default_rng(14).normal(0, noise, frame.shape)
    return frame


def dot(frame, x, y, value=85, radius=1):
    frame[y-radius:y+radius+1, x-radius:x+radius+1] += value


class StripParticle(unittest.TestCase):
    def test_m3_crossing_beats_streak_hot_pixel_and_partial_overlap(self):
        for noise in (0, 4):
            a = stripes(noise=noise)
            dot(a, 128, 65)
            dot(a, 22, 58, 120)  # stops one row short
            a[25, 45:60] += 160
            a[90, 120] += 150
            report = rank(a, 'm3')
            self.assertEqual(report['status'], 'strong')
            spot, = report['candidates']
            self.assertEqual(spot['image_xy'], [128, 65])
            self.assertEqual(spot['gap_y'], [64, 67])
            self.assertEqual(spot['support_px'], [3, 3])
            self.assertGreaterEqual(report['rejected_shape'], 2)
            self.assertGreaterEqual(report['rejected_gap'], 1)

    def test_comb_isolation_and_truncated_gaps(self):
        a = stripes(16, 9)
        dot(a, 45, 68)
        dot(a, 72, 97, 137)  # touches a tooth
        dot(a, 80, 28, 120)  # on a tooth
        dot(a, 62, 6, 130)   # gap open at image boundary
        report = rank(a, 'comb')
        self.assertEqual(report['status'], 'strong')
        spot, = report['candidates']
        self.assertEqual(spot['image_xy'], [45, 68])
        self.assertEqual(spot['gap_y'], [64, 73])
        self.assertGreaterEqual(report['rejected_gap'], 1)
        self.assertEqual(rank(a, 'm3')['status'], 'no_signal')

    def test_ambiguity_even_when_only_one_result_requested(self):
        a = stripes(16, 9)
        dot(a, 110, 84, 90)
        dot(a, 56, 36, 65)
        both = rank(a, 'comb')
        self.assertEqual([p['image_xy'] for p in both['candidates']], [[110, 84], [56, 36]])
        one = rank(a, 'comb', n=1)
        self.assertEqual(one['status'], 'ambiguous')
        self.assertEqual(one['candidates'], both['candidates'][:1])

    def test_global_indices_bit_depth_and_json(self):
        a = stripes(16, 9)
        dot(a, 87, 100)
        dot(a, 153, 52, 120)
        a = a.astype(np.uint8)
        box = (22, 14, 143, 126)
        report = rank(a, 'comb', bounds_px=box)
        self.assertEqual(report['status'], 'strong')
        spot, = report['candidates']
        self.assertEqual(spot['image_xy'], [87, 100])
        self.assertEqual(spot['gap_y'], [96, 105])
        high = Image.fromarray(a.astype(np.uint16) * 256)
        self.assertEqual(rank(high, 'comb', bounds_px=box), report)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_weak_peak_and_no_evidence(self):
        a = stripes()
        dot(a, 128, 65, 11)
        self.assertEqual(rank(a, 'm3')['status'], 'weak')
        self.assertEqual(rank(stripes(noise=0), 'm3')['status'], 'no_signal')
        for frame in (np.zeros_like(a), a.T, a[:8], a[:, :8],
                      np.random.default_rng(17).normal(size=a.shape)):
            self.assertEqual(rank(frame, 'm3')['status'], 'no_stripes')

    def test_survey_fallback_proposes_without_asserting_contact(self):
        frame = stripes(noise=1).astype('uint8')
        frame[73:75, 74:77] += 80
        frame[33, 57:74] += 70
        box = (20, 20, 163, 120)
        a = survey_spots(frame, bounds_px=box, n=1)
        self.assertEqual(a, survey_spots(frame.astype('uint16')*256, bounds_px=box, n=1))
        self.assertEqual(a[0]['image_xy'][0], 75)
        self.assertIn(a[0]['image_xy'][1], [73, 74])
        self.assertNotIn('contact', a[0])
        with self.assertRaises(ValueError):
            survey_spots(frame, bounds_px=(0, 0, 2, 2))

    def test_invalid_inputs(self):
        a = stripes()
        for frame in (a[..., None], a[0], np.full_like(a, np.nan), a.astype(bool)):
            with self.assertRaises(ValueError):
                rank(frame, 'm3')
        with self.assertRaises(ValueError):
            rank(a, 'unknown')
        for opts in (dict(n=0), dict(n=True), dict(n=2.5), dict(bounds_px=1),
                     dict(bounds_px=(5, 5, 5, 50)), dict(bounds_px=(0, 0, 181, 100)),
                     dict(bounds_px=(5, 5, 35.5, 70)), dict(bounds_px=(5, -1, 35, 70))):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                rank(a, 'm3', **opts)


if __name__ == '__main__':
    unittest.main()
