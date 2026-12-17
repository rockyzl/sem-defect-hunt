"""Small regression checks for fixed-view stress reporting."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import stability2367 as study
else:
    from validation import stability2367 as study


class FixedViews(unittest.TestCase):
    def test_normalization(self):
        original, changed = {'pixel':[0,0]}, {'pixel':[3,4]}
        self.assertAlmostEqual(study.drift(3,original,changed,.3),1)
        self.assertAlmostEqual(study.drift(6,original,changed,.3),.5)
        self.assertAlmostEqual(study.drift(2,{'value':5},{'value':5.2},.3),1)
        self.assertAlmostEqual(study.drift(7,{'value':10},{'value':9.4},.3),2)

    def test_reproducible_and_independent_noise(self):
        a=np.full((100,100),30000,dtype=np.uint16)
        b=study.perturb(a,'noise2',(2,8,1))
        np.testing.assert_array_equal(b,study.perturb(a,'noise2',(2,8,1)))
        self.assertFalse(np.array_equal(b,study.perturb(a,'noise2',(2,8,2))))
        self.assertLess(abs(float(b.std())/65535-.02),.001)
        self.assertTrue((a==30000).all())

    def test_contrast_and_blur(self):
        a=np.array([[0,20000,40000]],dtype=np.uint16)
        np.testing.assert_array_equal(study.perturb(a,'contrast90',()),[[2000,20000,38000]])
        np.testing.assert_array_equal(study.perturb(a,'contrast110',()),[[0,20000,42000]])
        b=study.perturb(a,'blur1',())
        self.assertEqual(b.dtype,np.uint16)
        self.assertGreater(b[0,0],0)
        self.assertLess(b[0,-1],40000)
        with self.assertRaises(ValueError):
            study.perturb(a,'unknown',())

    def test_holds_are_not_zero_drift_estimates(self):
        items=[dict(status='hold'),dict(status='rescan')]
        self.assertIsNone(study.summarize(items)['max_drift_tol'])
        items.append(dict(status='estimate',drift_tol=1.1))
        summary=study.summarize(items)
        self.assertEqual((summary['estimates'],summary['holds'],summary['rescans']),(1,1,1))
        self.assertEqual(summary['above_one_tol'],1)
        self.assertEqual(summary['median_drift_tol'],1.1)

    def test_result_excludes_raw_answers_and_preserves_hold_types(self):
        cases=[{'value':5},{'value':5},{'hold':'no fit'},{'scans':[{}],'reason':'enlarge'},ValueError()]
        with patch.object(study.planner,'propose',side_effect=cases):
            r=study.compare(2,8,[(None,{'readouts':{'pixel':1e-7}})])
        self.assertNotIn('value',str(r))
        self.assertEqual([i['status'] for i in r['changes'].values()],
                         ['estimate','hold','rescan','hold'])


if __name__=='__main__':
    unittest.main()
