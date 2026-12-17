import unittest
if __package__:
    from .validation import guarded9
else:
    from validation import guarded9


class NarrowBandTests(unittest.TestCase):
    def test_two_correlated_signals_do_not_resolve_boundary(self):
        case=dict(locked=None,area=.082,outer=.084,n_edges=5,n_outer=5,advisory=True,
                  area_review='narrow or halo, independent view required')
        self.assertIsNotNone(guarded9.trial_advice(case)['review_rad'])
        result=guarded9.review(case)
        self.assertIsNone(result['review_rad'])
        self.assertTrue(result['needs_independent_boundary'])
        self.assertIs(result['submit'],False)

    def test_keep_ordinary_review_nonbinding(self):
        case=dict(locked=.19,area=.185,outer=.20,n_edges=6,n_outer=0,advisory=False,
                  area_review='cross-check only')
        result=guarded9.review(case)
        self.assertEqual(result['review_rad'],case['locked'])
        self.assertIs(result['submit'],False)
