"""Frozen Q8 one-point probe, using synthetic combs only."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import speck8
else:
    from validation import speck8


def comb(seed,peak=False):
    a=np.random.default_rng(seed).normal(30,6,(768,1024))
    for j in range(88,668,30):
        a[j:j+18,300:705]+=60
    if peak:
        a[88+9*30+24,511]+=100
    return np.clip(a*256,0,65535).astype(np.uint16)


class SpeckProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[dict(frame=i,n=8,r=1,mag=562,det='bse',tilt=0) for i in range(12)]
        cls.clean={10:comb(10),11:comb(11)}
        cls.one={10:comb(10,True),11:cls.clean[11]}

    def test_blank(self):
        self.assertEqual(speck8.check_pair(self.clean)['action'],'hold')

    def test_single_and_erased(self):
        with patch.object(speck8.quick8,'plan',return_value={'hold':'no peak'}):
            out=speck8.propose(self.rows,self.one)
        self.assertEqual(out['action'],'reimage')
        self.assertFalse(out['submit'])
        self.assertEqual((out['frame'],out['pixel']),(10,[511,382]))
        self.assertEqual(speck8.check_pair(speck8.erase(self.one,out))['action'],'hold')

    def test_conflict(self):
        two={10:self.one[10],11:comb(11,True)}
        self.assertEqual(speck8.check_pair(two)['action'],'hold')
        self.assertEqual(speck8.select([(9,36,10,0,0),(7.9,30,11,0,0)])['action'],'hold')

    def test_primary_precedence(self):
        with patch.object(speck8.quick8,'plan',return_value={'scans':[{}]}):
            out=speck8.propose(self.rows,self.one)
        self.assertEqual(out['action'],'defer_to_primary')
        self.assertFalse(out['submit'])

    def test_isolate_session_and_view(self):
        for rows in [self.rows[:-1],self.rows+[{}],
                     self.rows[:-1]+[dict(self.rows[-1],r=2)],
                     self.rows[:-1]+[dict(self.rows[-1],mag=100)]]:
            self.assertEqual(speck8.propose(rows,self.one)['action'],'hold')
        self.assertEqual(speck8.check_pair({10:self.one[10]})['action'],'hold')
        bad={10:self.one[10].astype(np.uint8),11:self.one[11]}
        self.assertEqual(speck8.check_pair(bad)['action'],'hold')
