"""Synthetic tests for the offline geometric consistency judge."""
import json
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import equivariance as eq
else:
    import equivariance as eq


def frame(q, mag=1000):
    meta = dict(q=q, practice_run=1, frame=0, charging=False, pitch_m=.127/(1024*mag),
                controls=dict(detector='bse', mag=mag), stage_m=dict(x=0.,y=0.))
    return np.ones((768,1024),dtype=np.uint16),meta


class Equivariance(unittest.TestCase):
    def test_known_pixel_centers(self):
        a = np.zeros((90, 140), dtype=np.uint16)
        a[38, 75] = 1
        for edit in eq.TRANSFORMS.values():
            out = eq.transform(a, edit)
            y,x = np.argwhere(out)[0]
            for q in (3,6):
                self.assertEqual(eq.residual(q, [75.5,38.5], [x+.5,y+.5], a.shape,.2,edit),0)
        self.assertEqual(eq.residual(3,[0,0],[3,4],a.shape,.5,eq.IDENTITY),2.5)
        self.assertEqual(a[38,75],1)

    def test_sizes(self):
        for q in (2,7):
            self.assertAlmostEqual(eq.residual(q, 10.,10.3,(768,1024),.1,eq.IDENTITY),.03)
            with self.assertRaises(ValueError):
                eq.residual(q, 10.,float('nan'),(768,1024),.1,eq.IDENTITY)

    def test_no_wrap(self):
        a = np.arange(20).reshape(4,5)
        moved = eq.transform(a, (1,1,1,-1))
        self.assertEqual(moved[0,0],a[1,0])
        self.assertEqual(moved[-1,-1],a[-1,-2])

    def test_both_pitches_agree_after_edit(self):
        _,wide = frame(6,100)
        _,detail = frame(6,650)
        detail['stage_m']['x'] = 5e-5
        for edit in eq.TRANSFORMS.values():
            stages = [eq._state(r,edit,detail['pitch_m'])['readouts']['stage']['x']
                      for r in (wide,detail)]
            a = stages[0] + (edit[0]*5e-5/wide['pitch_m']-edit[2])*wide['pitch_m']
            b = stages[1] - edit[2]*detail['pitch_m']
            self.assertAlmostEqual(a,b,places=12)

    def test_disagreement_and_abstention_count(self):
        with patch.object(eq,'_estimate',side_effect=[10,10.5,None,10.1,10,10]):
            report = eq.check(2,[frame(2)])
        self.assertEqual(report['status'],'disagreement')
        self.assertEqual(report['within'],3)
        self.assertEqual(len(report['exceeded']),1)
        self.assertEqual(report['unavailable'],1)
        self.assertNotIn('diameter_um',json.dumps(report))
        empty = eq.check(3,[frame(3)])
        self.assertEqual(empty['status'],'native_missing')
        self.assertEqual(empty['unavailable'],len(eq.TRANSFORMS))

    def test_translations_reject_fixed_center_at_highest_location_magnifications(self):
        for q, frames in ((3, [frame(3,2200)]), (6,[frame(6,100),frame(6,900)])):
            with patch.object(eq,'_estimate',return_value=[512.,384.]):
                report = eq.check(q,frames)
            self.assertEqual(report['status'],'disagreement')
            self.assertEqual(report['exceeded'],['right_up','left_down'])

    def test_invalid_scale_or_different_run(self):
        wide,detail = frame(7,100),frame(7,2000)
        detail[1]['practice_run'] = 2
        with self.assertRaises(ValueError):
            eq.check(7,[wide,detail])
        a,r = frame(2)
        with self.assertRaises(ValueError):
            eq.check(2,[(a,dict(r,pitch_m=float('nan')))])


if __name__=='__main__':
    unittest.main()
