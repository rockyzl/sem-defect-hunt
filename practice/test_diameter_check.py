"""Synthetic BSE disk tests. No instrument data or answers."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from . import diameter_check as dc
else:
    import diameter_check as dc


def disk():
    y,x = np.ogrid[:256,:256]
    return (8000 + 36000*((x-121)**2 + (y-138)**2 <= 56**2)).astype(np.uint16)


class DiameterCheck(unittest.TestCase):
    def test_uncharged_disk(self):
        for warning, action in ((True,'repeat_bse_after_clear'), (False,'compare_clean_etd'),
                                (None,'acquire_clean_bse')):
            report = dc.check(disk(), .03, detector='bse', charging=False,
                              etd_charging=warning)
            self.assertEqual(report['status'],'hold_for_review')
            self.assertEqual(report['next_action'],action)
            self.assertEqual(report['valid_axes'],72)
            self.assertAlmostEqual(report['diameter_um'],112*.03,delta=.05)
            json.dumps(report,allow_nan=False)

    def test_block_before_measurement(self):
        for det, charge, pitch in [('bse',True,.02),('bse',0,.02),('bse',None,.02),
                                   ('etd',False,.02),('bse',False,float('nan')),
                                   ('bse',False,False),('bse',False,0)]:
            with patch.object(dc,'_chords',side_effect=AssertionError):
                result = dc.check(disk(), pitch, detector=det, charging=charge)
                self.assertEqual(result['status'],'blocked')
                self.assertNotIn('diameter_um',result)

    def test_weak_or_incomplete_boundaries(self):
        for a in (np.full_like(disk(),9000),ndi.gaussian_filter(disk(),9),
                  np.roll(disk(),106,axis=1)):
            result = dc.check(a,.03,detector='bse',charging=False)
            self.assertEqual(result['status'],'reacquire')
            self.assertNotIn('diameter_um',result)

    def test_no_override_of_primary_review_or_disagreement(self):
        for diameter, review in [(3.36,True),(4.,False)]:
            with patch.object(dc.particle_size,'measure',
                              return_value=dict(diameter_um=diameter,review=review)):
                result=dc.check(disk(),.03,detector='bse',charging=False,etd_charging=True)
                self.assertEqual(result['status'],'reacquire')
                self.assertEqual(result['next_action'],'repeat_bse_after_clear')
                self.assertNotIn('diameter_um',result)


if __name__=='__main__':
    unittest.main()
