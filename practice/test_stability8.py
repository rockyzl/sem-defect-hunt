"""Offline invariants for isolated Q8 view sensitivity checks."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import stability8 as study
else:
    from validation import stability8 as study


class Stability8(unittest.TestCase):
    def test_repeatable_changes(self):
        a = np.arange(65536, dtype=np.uint16).reshape((256,256))
        self.assertIs(study.perturb(a,'clean',8,0),a)
        self.assertEqual(study.perturb(a,'darker',8,0)[0,0],0)
        self.assertEqual(study.perturb(a,'lighter',8,0)[-1,-1],65535)
        a1 = study.perturb(a,'noise',8,10)
        np.testing.assert_array_equal(a1,study.perturb(a,'noise',8,10))
        self.assertFalse(np.array_equal(a1,study.perturb(a,'noise',8,11)))
        self.assertEqual(a1.dtype,np.uint16)

    def test_unknown_is_not_drift(self):
        base=((0,),[[2,3],[4,5]])
        rows=[dict(pitch=.01)]
        self.assertEqual(study.assess(base,None,rows)['status'],'hold')
        self.assertEqual(study.assess(None,None,rows)['status'],'baseline_hold')
        changed=((1,),[[2,3],[4,5]])
        self.assertEqual(study.assess(base,changed,rows),dict(status='different_view'))
        shifted=((0,),[[2,3],[7,9]])
        self.assertEqual(study.assess(base,shifted,rows)['max_shift_um'],.05)

    def test_survey_limit(self):
        def check(_,rows,reader):
            self.assertEqual(len(rows),12)
            self.assertEqual(reader(10),'bse')
            return dict(hold='ambiguous')
        with patch.object(study.quick8,'plan',check):
            self.assertIsNone(study.proposal('survey',list(range(14)),{10:'bse'}))

    def test_probe_requires_agreement(self):
        images={i:np.zeros((5,5),dtype=np.uint16) for i in (10,11)}
        a=((10,8900),[[2,2]])
        b=((10,8900),[[2,3]])
        for choices,expected in [((a,b),None),((a,None),None),((a,a),a)]:
            with patch.object(study,'proposal',side_effect=choices):
                self.assertEqual(study.probe([],images),expected)

    def test_zoom_change(self):
        a=((11,8900),[[1,2]])
        b=((11,5650),[[1,2]])
        self.assertEqual(study.assess(a,b,[])['status'],'same_site_changed_zoom')
