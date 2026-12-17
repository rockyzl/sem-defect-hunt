from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import automatic8 as a, fast_auto8 as fast
else:
    from validation import automatic8 as a, fast_auto8 as fast


class FastEight(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(n=8, r=1, frame=i, tilt=0, det='bse', mag=562)
                     for i in range(12)]
        self.image = np.zeros((768,1024),dtype=np.uint16)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.pool.shutdown)

    def test_hold_only_once(self):
        called=[]
        hits = [[(12,44,10,120,230)],[(5,11,11,130,170)]]
        def primary(_, rows, *, reader, map_fn):
            list(map_fn(reader, (10,11)))
            return dict(hold='weak')
        with patch.object(a.quick8,'plan',side_effect=primary) as func, \
                patch.object(a.speck8,'candidates',side_effect=lambda im,i:hits[i-10]):
            out=a.plan(self.rows,lambda i:called.append(i) or self.image,pool=self.pool)
            func.assert_called_once()
            self.assertCountEqual(called,[10,11])
            self.assertEqual(out['route'],'fallback')
            self.assertEqual(out['scans'][0]['pixel'],[120,230])
            self.assertNotIn('pixel',out)
            self.assertFalse(out['submit'])

    def test_block_invalid_surveys(self):
        with patch.object(a.quick8,'plan',return_value=dict(hold='weak')), \
                patch.object(a.speck8,'candidates') as check:
            for key,v in [('det','etd'),('mag',561),('n',9),('r',2),('tilt',2),('frame',3)]:
                rows=self.rows[:-1]+[dict(self.rows[-1],**{key:v})]
                out=a.plan(rows,lambda i:self.image,pool=self.pool)
                self.assertEqual(out['action'],'hold')
            check.assert_not_called()

    def test_no_prediction_after_analysis_error(self):
        with patch.object(a.quick8,'plan',side_effect=ValueError), \
                patch.object(a.speck8,'candidates') as check:
            out=a.plan(self.rows,lambda i:self.image,pool=self.pool)
            self.assertEqual(out['action'],'hold')
            check.assert_not_called()

    def test_pool_mismatch_fails_before_grading(self):
        def replay(folder,n,*,pool):
            return dict(commands_matched=4,route='fallback',replay_ms=5),[int(pool is None),0]
        with patch.object(a,'replay',side_effect=replay),patch.object(a,'_first') as grade:
            with self.assertRaises(ValueError):
                fast.compare(Path('.'),2)
            grade.assert_not_called()
