import math
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
if __package__:
    from .validation.tilt9 import offsets, pair
else:
    from validation.tilt9 import offsets, pair


def fixture(angle, width, pitched=1.55, bias=0.0, halo=False):
    # Orthographic ellipse at each end, bright visible wall. In this isolated
    # geometric fixture the surface between front arcs has constant intensity.
    shift,d,c=offsets(angle)
    y,x=np.ogrid[-383.5:384,-511.5:512]
    top=130.
    flat=(np.hypot(x,y)>top)&(np.hypot(x,y)<top+width)
    t=np.hypot(x*pitched,(y*pitched+d-bias)/c)<top
    b=np.hypot(x*pitched,(y*pitched-bias)/c)<top+width
    mid=(abs(x*pitched)<top)&(y*pitched>=-d+bias)&(y*pitched<bias)
    visible=((mid|b)&~t).astype(float)
    if halo:
        q=np.hypot(x*pitched,(y*pitched-bias)/c)
        visible+=.85*((q>top+width+20)&(q<top+width+45))
    def img(m):
        return (10000+28000*gaussian_filter(m.astype(float),2.1)).astype(np.uint16)
    return img(flat),img(visible),1.,pitched,angle,shift


class TiltTests(unittest.TestCase):
    def test_parallax(self):
        shift,d,c=offsets(18)
        self.assertAlmostEqual(shift,26.6434,3)
        self.assertAlmostEqual(d,185.410,2)
        self.assertAlmostEqual(c,.9511,4)
        with self.assertRaises(ValueError):
            offsets(0)

    def test_equivalent_width_across_tilts(self):
        for angle,width,bias in [(18,51,66),(23,105,-40),(13,68,0)]:
            v=pair(*fixture(angle,width,bias=bias))
            self.assertEqual(v['status'],'review',v)
            self.assertFalse(v['submit'])
            self.assertAlmostEqual(v['hypothesis_rad'],math.atan(width/600),delta=.005)

    def test_flat_or_bad_match_abstains(self):
        a,b,p,q,angle,shift=fixture(18,60)
        for args in [(a,a,p,p,angle,shift),(a,b,p,q,angle,0),
                     (a,np.zeros_like(b),p,q,angle,shift),(a,b.astype(np.uint8),p,q,angle,shift)]:
            self.assertEqual(pair(*args)['status'],'hold')

    def test_second_boundary_abstains(self):
        v=pair(*fixture(18,50,halo=True))
        self.assertEqual(v['status'],'hold')
        self.assertNotIn('hypothesis_rad',v)

    def test_concentric_brightness_is_not_parallax(self):
        a,b,p,q,angle,shift=fixture(18,50)
        c=offsets(angle)[2]
        y,x=np.ogrid[-383.5:384,-511.5:512]
        dist=np.hypot(x*q,y*q/c)
        ring=(10000+30000*((dist<180)&(dist>130))).astype(np.uint16)
        v=pair(a,ring,p,q,angle,shift)
        self.assertEqual(v['status'],'hold')
        self.assertIn('brightness_ring',v)
        self.assertLess(abs(v['brightness_ring']['apparent_y_difference_nm']),2)
        self.assertNotIn('hypothesis_rad',v)
