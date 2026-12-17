"""Synthetic follow-up sequences. No challenge answers or live connection."""
import math
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import competition_agent as ca
    from .demo_competition import fixture
    from .test_method_router import scan, image
else:
    import competition_agent as ca
    from demo_competition import fixture
    from test_method_router import scan, image


def state(i, det, x=0., mag=135000, charged=False, used=10):
    s = scan(mag,det)
    s['readouts']['stage']['x'] = s['controls']['stageX'] = x*1e-6
    s['readouts']['scan']['frame'] = i
    s['readouts']['charging'] = charged
    s['run'] = dict(time_used=i, actions_used=used, attempts_used=0)
    return s


class Diameter(unittest.TestCase):
    def setUp(self):
        self.agent = ca.CompetitionAgent(fixture())
        self.agent.bind(self.agent.cid,'disk')
        y,x = np.ogrid[:768,:1024]
        self.img = (8000+36000*((x-512)**2+(y-384)**2 < 100**2)).astype(np.uint16)

    def view(self,i,det='bse',x=0.,charged=False,sharp=True):
        s = state(i,det,x,5000,charged)
        return self.agent.observe('disk',None if charged else self.img,s,fresh=True,
                                  observations=dict(sharp=sharp,visible=True))

    def test_charged_etd_has_no_pixels(self):
        self.view(1)
        a = self.view(2,'etd',charged=True)
        self.assertEqual(a['next_check'],'repeat_bse_after_clear')
        self.assertIsNone(a['candidate_SI'])
        self.assertEqual(a['recovery']['reference_frame'],1)
        b = self.view(3)
        self.assertTrue(b['recovery']['matched'])
        self.assertAlmostEqual(b['recovery']['repeat_gap'],0.)
        self.assertIsNone(b['candidate_SI'])
        self.assertEqual(b['next_check'],'acquire_clean_etd_same_position')

    def test_previous_must_be_sharp_and_same_position(self):
        self.view(1,sharp=False)
        self.assertNotIn('prior',self.view(2,'etd',charged=True)['recovery'])
        self.view(3)
        self.assertNotIn('prior',self.view(4,'etd',x=.9,charged=True)['recovery'])


class Pillars(unittest.TestCase):
    def setUp(self):
        description = dict(fixture(),id='hunt-cone-angle',title='Pillar taper',
                           brief='Measure the pillar taper angle in radians.')
        description['answer_format']['tolerance']=.10
        self.agent = ca.CompetitionAgent(description)
        self.agent.bind(self.agent.cid,'array')
        self.i = 0

    def view(self,site,det='inlens',x=None,a=.1,marks=False,error=1.,sharp=True,
             manual=False,used=10,mag=135000,falloff=None):
        self.i+=1
        s = state(self.i,det,site if x is None else x,mag,used=used)
        obs = dict(sharp=sharp,visible=True,test_array=True,outer_edge_resolved=True)
        if marks:
            span = .6*math.tan(.1)/(s['readouts']['pixel']*1e6)
            obs.update(blind_radii_px=[120.,120.+span],edge_error_px=error)
        if manual:
            obs['boundary_angle_rad']=.1
        row = dict(site=site,ridges=a,falloff=a if falloff is None else falloff)
        with patch.object(ca.method_router.angle_policy,'observe',return_value=row):
            out = self.agent.observe('array',image(),s,fresh=True,site=site,observations=obs)
        self.assertFalse(out['submit'])
        return out

    def test_replication_requires_distinct_sites(self):
        self.view(0)
        self.assertEqual(self.view(0)['recovery']['distinct_sites'],1)
        for site,x in [(1,.01),(0,1.)]:
            self.assertEqual(self.view(site,x=x)['next_check'],'resolve_physical_site_conflict')
        self.assertEqual(self.view(1,sharp=False)['next_check'],'verify_array_and_outer_edge')
        self.assertEqual(self.view(0,'etd')['next_check'],'identify_distinct_pillar')

    def test_one_detector_does_not_certify_itself(self):
        self.view(0)
        r = self.view(1)
        self.assertEqual(r['next_check'],'same_pillar_other_detector')
        self.assertEqual(r['recovery']['target_site'],1)
        self.assertEqual(r['recovery']['detector'],'etd')
        self.assertIsNone(r['candidate_SI'])
        self.assertIsNone(self.view(1,'etd',manual=True)['candidate_SI'])
        self.assertIsNone(self.view(0,'etd')['candidate_SI'])

    def test_second_detector_and_external_marks(self):
        self.view(0)
        self.view(1)
        self.view(1,'etd',marks=True)
        r = self.view(0,'etd',mag=115000,marks=True)
        self.assertAlmostEqual(r['candidate_SI']['value'],.1)
        self.assertEqual(r['recovery']['marked_sites'],2)
        self.assertIsNone(self.view(0,'etd')['candidate_SI'])

    def test_bad_detector_agreement(self):
        self.view(0,a=.096)
        self.view(1,a=.104)
        self.view(1,'etd',a=.096)
        r = self.view(0,'etd',a=.104,manual=True)
        self.assertEqual(r['next_check'],'inspect_physical_boundaries')
        self.assertIsNone(r['candidate_SI'])

    def test_same_bias_and_large_edge_uncertainty(self):
        self.view(0)
        self.view(1)
        self.view(1,'etd',marks=True)
        r = self.view(0,'etd',marks=True,error=7.)
        self.assertIsNone(r['candidate_SI'])
        self.assertEqual(r['next_check'],'remeasure_top_and_base')
        self.assertIsNone(self.view(0,'etd',marks=True,manual=True)['candidate_SI'])

    def test_do_not_recommend_unavailable_control_or_exhaust_budget(self):
        self.agent.locked.add('detector')
        self.assertEqual(self.view(0)['recovery']['unavailable'],'detector')
        self.assertEqual(self.view(1,used=149)['action'],'stop')
