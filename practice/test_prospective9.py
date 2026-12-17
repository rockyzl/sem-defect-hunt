import unittest
if __package__:
    from .validation.prospective9 import recommend
else:
    from validation.prospective9 import recommend


class ProspectTests(unittest.TestCase):
    def report(self):
        return dict(paired_sites=[1,2],excluded=[],sensitivity={'worst':.12},reasons=[],
                    frames=[dict(site=s,detector=d,contact=.1,falloff=.08,marks={})
                            for s in (1,2) for d in ('etd','inlens')],
                    summary=dict(ridges=dict(paired_sites=[]),contact=dict(paired_sites=[1,2])))

    def test_shadow_only(self):
        x=recommend(self.report())
        self.assertAlmostEqual(x['value'],.094)
        self.assertFalse(x['automatic_submission'])
        self.assertTrue(x['requires_review'])

    def test_hold_excluded(self):
        a=self.report()
        a['excluded']=[14]
        self.assertIsNone(recommend(a)['value'])

    def test_requires_two_locations(self):
        a=self.report()
        a['paired_sites']=[1]
        self.assertIsNone(recommend(a)['value'])

    def test_insufficient_contrast(self):
        a=self.report()
        for t in a['frames']:
            t['falloff']=None
        self.assertIsNone(recommend(a)['value'])
