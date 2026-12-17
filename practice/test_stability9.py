import json
import unittest

if __package__:
    from .validation.stability9 import certificate, evaluate
else:
    from validation.stability9 import certificate, evaluate


class Stability9Tests(unittest.TestCase):
    def test_acceptance_only_identifies_an_interval(self):
        self.assertEqual(certificate('0.2',[('0.2',True)]), 'must_pass')
        self.assertEqual(certificate('0.201',[('0.2',True)]), 'ambiguous')
        self.assertEqual(certificate('0.25',[('0.2',True)]), 'must_fail')

    def test_touching_closed_intervals(self):
        # Exactly one true angle could let both pass. The endpoint matters.
        self.assertEqual(certificate('0.11',[('0.09',True)]), 'ambiguous')
        self.assertEqual(certificate('0.11',[('0.09',True), ('0.11',False)]), 'must_fail')
        self.assertEqual(certificate('0.10',[('0.09',True), ('0.11',True)]), 'must_pass')

    def test_miss_can_resolve_uncertainty_on_either_side(self):
        self.assertEqual(certificate('0.16',[('0.17',False), ('0.2',True)]), 'must_fail')
        self.assertEqual(certificate('0.205',[('0.17',False), ('0.2',True)]), 'must_pass')
        self.assertEqual(certificate('0.25',[('0.24',False), ('0.2',True)]), 'must_fail')

    def test_reject_bad_observations(self):
        for observations in [[],[(1,False)], [(0,True)], [(1,1)], [(1,True),(1,False)]]:
            with self.assertRaises(ValueError):
                certificate(1,observations)

    def test_output_has_no_estimate_or_submission(self):
        base=dict(status='uncorroborated',compared_sites=1,advisory=False,estimate=.234567)
        held=dict(status='hold',compared_sites=0,advisory=True,estimate=None)
        r=evaluate(4,dict(original=base,noise=held),[('.263145',True)])
        self.assertEqual(r['tests']['noise']['implication'],'withheld')
        self.assertTrue(r['tests']['noise']['advisory_changed'])
        for text in ('0.234567','0.263145','estimate','answer_SI'):
            self.assertNotIn(text,json.dumps(r))
