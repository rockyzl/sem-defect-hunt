"""Offline tests with synthetic BSE frames and stage coordinates in metres."""
import unittest

import numpy as np

import wide_particle as wide


def frame(*spots, mag=100, stage=(0, 0)):
    a = np.full((768, 1024), 10000, np.uint16)
    y, x = np.ogrid[:768, :1024]
    for col, row, radius, value in spots:
        a[(x-col)**2 + (y-row)**2 <= radius**2] = value
    controls = dict(wide.SURVEY, mag=mag, stageX=stage[0], stageY=stage[1])
    r = dict(pixel=.127/(mag*1024), mag=mag, touchAlarm=False,
             stage=dict(x=stage[0], y=stage[1], rot=0, tilt=0))
    return a, dict(readouts=r, controls=controls)


class WideSurvey(unittest.TestCase):
    def test_four_stage_corners_and_outside_range(self):
        for field, row, sy in zip(wide.FIELDS, (706, 61), (-1, 1)):
            for col, sx in ((28, 1), (995, -1)):
                with self.subTest(x=sx, y=sy):
                    # A brighter spot 20 pixels farther out lies beyond 600 um.
                    a, meta = frame((col, row, 3, 48000), (col-20*sx, row, 3, 60000),
                                    stage=(0, field['stageY']))
                    peak, = wide.isolated(a, meta)
                    np.testing.assert_allclose(peak['stage_um'], [600*sx, 600*sy], atol=.5)

    def test_clipped_corner_inside_stage_range(self):
        a, meta = frame((1, 1, 3, 60000), (200, 200, 3, 48000),
                        stage=(-100e-6, -200e-6))
        peak, = wide.isolated(a, meta)
        self.assertEqual(peak['image_xy'], [200.5, 200.5])

    def test_overlap_merges_in_stage_coordinates(self):
        choices = []
        for field, row, value in zip(wide.FIELDS, (222, 545), (48000, 50000)):
            peak, = wide.isolated(*frame((410, row, 3, value), stage=(0, field['stageY'])))
            np.testing.assert_allclose(peak['stage_um'], [101.5*1270/1024, 0], atol=.4)
            choices.append(peak)
        self.assertEqual(wide.choose(choices), [choices[1]])

    def test_blank_and_weak_signal(self):
        for spots in ((), ((410, 222, 3, 20000),)):
            peaks = wide.isolated(*frame(*spots))
            self.assertEqual(len(peaks), len(spots))
            with self.assertRaisesRegex(ValueError, 'No strong'):
                wide.choose(peaks)

    def test_competing_peaks(self):
        peaks = wide.isolated(*frame((410, 222, 3, 48000), (614, 222, 3, 46000)))
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            wide.choose(peaks)

    def test_reject_invalid_readouts(self):
        a, meta = frame()
        for change in (dict(touchAlarm=True), dict(mag=550), dict(pixel=1e-6)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'geometry'):
                wide.isolated(a, dict(meta, readouts=dict(meta['readouts'], **change)))


class RefinedTarget(unittest.TestCase):
    def setUp(self):
        self.initial, = wide.isolated(*frame((410, 222, 3, 48000), stage=(0, -200e-6)))
        self.stage = tuple(v*1e-6 for v in self.initial['stage_um'])

    def check(self, col, row, radius, mag=550):
        return wide.check_target(*frame((col, row, radius, 48000), mag=mag, stage=self.stage),
                                 self.initial)

    def test_distance_from_survey(self):
        # At 550x, 7.5 pixels is 1.69 um. A diagonal 6.5 by 6.5 exceeds 1.8 um.
        result = self.check(519, 384, 18)
        self.assertAlmostEqual(result['stage_um'][0], self.initial['stage_um'][0]-1.69, places=2)
        with self.assertRaisesRegex(ValueError, 'Inconsistent image locations'):
            self.check(518, 390, 18)

    def test_small_target_must_match_before_and_after_zoom(self):
        self.assertEqual(self.check(512, 384, 9)['move']['mag'], 900)
        self.assertIn('stage_um', self.check(512, 384, 15, 900))
        for mag, radius, col in ((550, 9, 521), (900, 15, 526)):
            with self.subTest(mag=mag), self.assertRaisesRegex(ValueError, 'Inconsistent image'):
                self.check(col, 384, radius, mag)
