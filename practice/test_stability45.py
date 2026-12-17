"""Final-view drift must be physical, deterministic and separate from holds."""
import unittest

import numpy as np

if __package__:
    from .validation import stability45 as probe
else:
    from validation import stability45 as probe


class FinalViewStress(unittest.TestCase):
    def test_distinguish_hold_from_displacement(self):
        base=(100,100)
        self.assertEqual(probe.measure(base,None,.05),dict(outcome='hold'))
        self.assertEqual(probe.measure(base,(112,100),.025)['fraction'],.5)
        self.assertEqual(probe.measure(base,(114,100),.05)['outcome'],'large_drift')

    def test_noise_seed_by_frame(self):
        image=np.full((40,40),30000,dtype=np.uint16)
        row=dict(n=4,r=9,frame=9)
        a=probe.perturb(image,row,'noise2',False)
        self.assertEqual(a.dtype,np.uint16)
        np.testing.assert_array_equal(a,probe.perturb(image,row,'noise2',False))
        self.assertFalse(np.array_equal(a,probe.perturb(image,dict(row,frame=10),'noise2',True)))
        self.assertTrue(np.all(image==30000))

    def test_offset_preserves_micrometres(self):
        a=np.zeros((20,60),dtype=np.uint16)
        a[4,3]=60000
        for pitch in (.024,.036):
            row=dict(pitch=pitch)
            np.testing.assert_array_equal(a,probe.perturb(a,row,'last_shift',False))
            for mode in ('last_shift','both_shift'):
                b=probe.perturb(a,row,mode,True)
                self.assertAlmostEqual((np.argmax(b[4])-3)*pitch,probe.OFFSET_UM)

    def test_aggregation(self):
        cases=[dict(samples=dict(x={'outcome':'hold'},y={'outcome':'hold'})),
               dict(samples=dict(x={'outcome':'large_drift','fraction':1.2},
                                 y={'outcome':'within_one_tolerance','fraction':.13}))]
        r=probe.group(cases,('x','y'))
        self.assertEqual((r['probes'],r['holds'],r['specimens_with_hold']),(4,2,1))
        self.assertEqual((r['large_drift'],r['max_fraction']),(1,1.2))
        self.assertIsNone(probe.group(cases[:1],('x',))['max_fraction'])
