"""Regression checks for the read-only in-memory planning path."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

if __package__:
    from .validation import fast
else:
    from validation import fast


def png(a):
    buf=BytesIO()
    Image.fromarray(a).save(buf,format='PNG')
    return buf.getvalue()


def frame(n=4,r=1,i=0):
    return dict(n=n,r=r,frame=i,cmd={},mag=630,xy=[-468,-82],
                pitch=.2,det='bse',focus=30.,tilt=0.,accepted=True,
                answer_SI={'x':2.,'y':3.},image='forbidden.png')


class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=np.arange(768*1024,dtype=np.uint16).reshape(768,1024)
        cls.raw=png(cls.a)

    def test_requires_native(self):
        np.testing.assert_array_equal(fast.decode(self.raw), self.a)
        for a in (self.a[:24],self.a.astype(np.uint8), np.zeros_like(self.a)):
            with self.assertRaises(ValueError):
                fast.decode(png(a))

    def test_scope_and_order(self):
        with self.assertRaises(ValueError):
            fast.FastPlanner(9,1)
        with fast.FastPlanner(4,1) as p:
            for row in (frame(5),frame(r=2),frame(i=1)):
                with self.assertRaises(ValueError):
                    p.append(row,self.raw)
            with self.assertRaises(ValueError):
                p.append(frame(),b'no')
            row=frame()
            p.append(row,self.raw)
            row['xy'][0]=999
            self.assertEqual(p.rows[0]['xy'][0],-468)
            self.assertEqual(set(p.rows[0]),set(fast.FIELDS))
            self.assertIn('hold',p.plan())
            with self.assertRaises(ValueError):
                p.append(frame(), self.raw)
        self.assertFalse(p.rows)
        with self.assertRaises(ValueError):
            p.append(frame(),self.raw)

    def test_q4_reuse_is_specimen_local(self):
        with patch.object(fast.score4, 'candidates',return_value=[]) as score:
            for r in (1,2):
                with fast.FastPlanner(4,r,workers=1) as p:
                    for i in range(9):
                        row=frame(r=r,i=i)
                        if i>=3:
                            row['xy']=[-600.,600.]
                        p.append(row,self.raw)
                    for _ in range(2):
                        self.assertIn('hold', p.plan())
                    self.assertEqual(score.call_count,3*r)

    def test_corrupt_read_never_proposes(self):
        with fast.FastPlanner(5,1) as p:
            for i in range(10):
                p.append(frame(5,i=i),self.raw[:20] if i==0 else self.raw)
            self.assertIn('hold',p.plan())


if __name__=='__main__':
    unittest.main()
