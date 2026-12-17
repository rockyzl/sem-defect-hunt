import unittest
if __package__:
    from .validation.review9 import advise
else:
    from validation.review9 import advise


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.a = dict(area=.185,locked=.18,outer=.196,n_edges=6,n_outer=0,
                      area_review='cross-check only',advisory=False,falloff=.17)

    def verify(self,expected,**terms):
        d=advise(dict(self.a,**terms))
        self.assertIs(d['submit'],False)
        self.assertEqual(d['review_rad'],expected)

    def test_consensus_keeps_original(self):
        self.verify(.18)
        self.verify(.18,advisory=True)

    def test_weak_not_a_verdict(self):
        n=dict(area=.078,outer=.081,locked=.042,n_outer=4,
               area_review='narrow or halo, independent view required')
        self.verify(.081,**n)
        self.verify(None,**dict(n,n_outer=2))
        self.verify(None,**dict(n,outer=.043))

    def test_diffuse(self):
        self.verify(.116, area=.116,locked=.125,falloff=.104,outer=.132,advisory=True)
        self.verify(None,area=.116,locked=.125,falloff=.104,outer=.19,advisory=True)

    def test_bad_input(self):
        for x in [dict(n_edges=2),dict(n_outer=7),dict(area=True),
                  dict(area=float('nan')),dict(locked=None),dict(area_review=None),
                  dict(area=-1),dict(area=None),dict(advisory=0)]:
            self.verify(None,**x)
