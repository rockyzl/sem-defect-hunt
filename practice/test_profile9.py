import math
import unittest

import numpy as np

if __package__:
    from .validation import profile9 as p
else:
    from validation import profile9 as p


class ProfileChecks(unittest.TestCase):
    def test_area_resistant_to_moderate_blur(self):
        y,x=np.ogrid[:768,:1024]
        r=np.hypot(y-384,x-512)
        raw=np.where((r>=125)&(r<220),125.,70.)
        vals=[p.integrate(np.uint16(p.gaussian_filter(raw,s)*257),1.)
              for s in (1.,6.)]
        self.assertLess(abs(vals[1]/vals[0]-1),.04)

    def test_narrow_not_auto(self):
        out=p.estimate([5100.,5300.])
        self.assertFalse(out['submit'])
        self.assertIn('independent view',out['review'])
        self.assertLess(out['estimate_rad'],.1)

    def test_guard(self):
        for v in [[],[5000.],[4300.,9500.],[1.,46.],[17000.,18000.]]:
            self.assertIsNone(p.estimate(v)['estimate_rad'])

    def test_signal_fit(self):
        self.assertEqual(p.calibrate([(3.,8.),(5.,12.),(11.,24.)]),(2.,2.))
        self.assertAlmostEqual(p.estimate([9000.,9100.,9200.])['estimate_rad'],
                               math.atan((.0112*9100-10)/600),places=6)

    def test_invalid_frame(self):
        self.assertIsNone(p.integrate(np.zeros((768,1024),dtype=np.uint16),1.))
        with self.assertRaises(ValueError):
            p.integrate(np.zeros((768,1024),dtype=np.uint8),1.)
