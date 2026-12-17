"""Offline checks for Q1 stress analysis."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import stability1 as q
else:
    from validation import stability1 as q


class TestQ1Stress(unittest.TestCase):
    def test_image_integrity(self):
        a=np.linspace(0,65535,4096,dtype=np.uint16).reshape(64,64)
        original=a.copy()
        for condition in q.CONDITIONS:
            changed=q.change(a,condition,19,0)
            self.assertEqual(changed.shape,a.shape)
            self.assertEqual(changed.dtype,np.uint16)
            self.assertFalse(np.array_equal(changed,a))
            np.testing.assert_array_equal(changed,q.change(a,condition,19,0))
        np.testing.assert_array_equal(a,original)
        self.assertFalse(np.array_equal(q.change(a,'noise2',19,0),q.change(a,'noise2',19,1)))

    def test_candidate_ambiguity(self):
        with patch.object(q.wide,'isolated',side_effect=[
                 [dict(stage_um=[0,0],rank_score=24000)],
                 [dict(stage_um=[0,10],rank_score=22500)]]):
            self.assertEqual(q.pick([(None,None),(None,None)]),(None, 'ambiguous'))

    def test_abstention_excluded_from_drift(self):
        self.assertIsNone(q.drift(None,[0,0]))
        self.assertEqual(q.drift([0,0],[3,4]),2.5)
        trial=dict(survey='weak',fixed_detail='hold',magnification_changed=False,
                   survey_shift=None,detail_shift=None)
        result=q.summarize([trial,dict(trial,survey='selected',survey_shift=1.1)])
        self.assertEqual(result['survey']['withheld'],1)
        self.assertEqual(result['survey']['drift_gt_tolerance'],1)
        self.assertIsNone(result['detail']['max_shift_in_tolerances'])

    def test_detail_needs_extra_frame(self):
        with patch.object(q.wide,'check_target',return_value=dict(move=dict(mag=900))):
            self.assertEqual(q.refine([(None,None)],{}),(None,'extra_view_needed'))
