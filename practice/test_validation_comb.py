"""The zoom trigger deliberately remains separate from final localization."""
import unittest
import numpy as np
if __package__:
    from .validation.quick8 import tiny
else:
    from validation.quick8 import tiny


class TinySpot(unittest.TestCase):
    def test_narrow_comb_and_noise(self):
        a=np.full((768,1024),80.,dtype=float)
        a[:,500:734]=30
        for i in range(12,754,36):
            a[i:i+10,500:734]=90
        self.assertEqual(tiny(a),[])
        a[35,550]=180
        self.assertEqual(tiny(a),[])
        a[35,551]=148
        self.assertEqual(tiny(a)[0][1],[550,35])

    def test_constant(self):
        self.assertEqual(tiny(np.zeros((768,1024),dtype=np.uint16)),[])
