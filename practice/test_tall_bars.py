"""Regression tests for oversized Q8 survey bars, independent of the answer."""
import unittest
import numpy as np
if __package__:
    from .validation.quick8 import overview_bars
else:
    from validation.quick8 import overview_bars


def overview(height, offset=0, n=2):
    a=np.random.default_rng(21).normal(46,3,(768,1024))
    for x,y in [(350,250),(625,250+offset),(870,250)][:n]:
        a[y:y+height,x:x+14]+=120.
    # Pads make the effective thresholds similar to the overview.
    for k in range(6):
        a[60+92*k:110+92*k,68:118]+=130
    return a


class TallBars(unittest.TestCase):
    def test_sizes(self):
        for h in (145,194):
            pos=overview_bars(overview(h))
            np.testing.assert_allclose(pos,[[412,250+h/2],[577,250+h/2]],atol=2)

    def test_mismatched(self):
        for im in (overview(194,35),overview(194,n=1),overview(194,n=3),overview(260)):
            with self.assertRaises(ValueError):
                overview_bars(im)
