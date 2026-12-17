import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from .validation import narrow9 as n
else:
    from validation import narrow9 as n


class NarrowTests(unittest.TestCase):
    def test_smooth_bright_tail(self):
        r=np.arange(300)-100
        p=70+80*np.exp(-.5*((r-11)/12)**2)
        mode, estimate, rise=n.classify(gaussian_filter1d(p,2.4),1.,100)
        self.assertEqual(mode,'mid_height')
        self.assertGreater(estimate,rise)

    def test_double_fall(self):
        r=np.arange(300)-100
        p=np.interp(r,[-100,-12,-4,0,5,20,26,33,43,49,55,70,90],
                      [70,72,105,141,175,135,100,82,80,71,65,65,70])
        mode, estimate, rise=n.classify(gaussian_filter1d(p,2.4),1.,100)
        self.assertEqual(mode,'crest_to_tail')
        self.assertLess(estimate,rise)

    def test_non_narrow(self):
        r=np.arange(300)-100
        self.assertIsNone(n.classify(70+80*np.exp(-.5*((r-20)/25)**2),1.,100))
        self.assertIsNone(n.classify(np.ones(400),1.,100))
        with self.assertRaises(ValueError):
            n.profile(np.zeros((5,5)),1.)

    def test_site_quality_and_modes(self):
        a=('crest_to_tail',40,48)
        b=('mid_height',31,24)
        c=('crest_to_tail',57,65)
        for pairs in [[(a,a)],[(a,a),(a,c)],[(a,a),(b,b)],[(a,a),(c,c)]]:
            self.assertEqual(n.combine(pairs)['mode'],'hold')
        out=n.combine([(a,a),(a,a)])
        self.assertEqual(out['mode'],'crest_to_tail')
        self.assertFalse(out['submit'])
        self.assertTrue(out['requires_independent_review'])

    def test_remaining_interval(self):
        ok=dict(accepted=True,answer_SI={'value':.09},feedback='correct')
        miss=dict(accepted=False,answer_SI={'value':.1},feedback='value out of tolerance')
        self.assertIsNone(n.supported_fraction(.08,[miss]))
        self.assertEqual(n.supported_fraction(.09,[ok,miss]),1.)
        self.assertEqual(n.supported_fraction(.1,[ok,miss]),0.)
        self.assertEqual(n.supported_fraction(.1,[ok]),.5)
