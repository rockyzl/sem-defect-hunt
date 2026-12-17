"""Fabricated geometry and evidence only. No sessions, credentials or network."""
import json
import unittest

if __package__:
    from .answer_review import review
else:
    from answer_review import review


def specimen(q):
    mag = {1:900, 3:2000, 6:650, 7:1153, 9:135000}.get(q, 5000)
    c = dict(res='1024x768', mag=mag, detector='inlens' if q==9 else 'bse',
             tilt=0, rot=0, srot=0, bsX=0, bsY=0, stageX=10e-6, stageY=-2e-6)
    r = dict(mag=mag, pixel=.127/(1024*mag), beam=True, touchAlarm=False,
             charging=False, scan=dict(frozen=False), stage=dict(x=10e-6,y=-2e-6,tilt=0,rot=0))
    route = dict(intent=dict(q=q), submit=False, action='review', phase='detail')
    obs = dict(fresh=True, visible=True, sharp=True)
    if q == 1:
        strict = dict(stage_um=[10,-2], size_px=[28,26])
        route.update(method='localize.analyze', evidence=dict(stage_um=[10,-2], levels=[strict, strict]),
                     readiness=dict(recommendation='submit', checks=dict(stable_center=True)))
    elif q == 2:
        route.update(method='particle_size.measure',
                     evidence=dict(diameter_um=4, diameter_m=4e-6, review=False))
        obs.update(paired_clean=True, crosscheck_um=4.02)
    elif q == 3:
        route.update(method='pad_crack.candidates',evidence=[dict(image_xy=[511,386],span_px=60)])
        obs.update(both_tips=True,pad_interior=True)
    elif q in (4,5,8):
        route.update(action='annotate',method='submit_guard.assess',evidence=None)
        obs.update(span_px=24, center_px=[512,384], repeat_um=[10,-2], uncertainty_um=.08)
        obs.update({4:dict(m4=True,full_width_break=True),
                    5:dict(m3=True,metal_particle=True,adjacent_tracks=True,contact_a=True,contact_b=True),
                    8:dict(in_comb_gap=True,isolated=True)}[q])
    elif q in (6,7):
        checks = dict(four_edges=True, stable_edges=True, square=True, scale=True, center=True)
        e = dict(q=q, status='review', checks=checks, stage_um=[10,-2], axes_px=[200,200],
                 side_um=r['pixel']*1e6*200)
        route.update(method='lens_square.measure',evidence=e)
        obs['bare_substrate' if q==6 else 'intact_film'] = True
    else:
        summaries = {m:dict(sites=2,angle_rad=a,max_deviation=.005)
                     for m,a in [('ridges',.1),('falloff',.101)]}
        d = dict(method='ridges',angle_rad=.1,sites=summaries)
        route.update(method='angle_policy.resolve',phase='pillar',evidence=dict(decision=d))
        obs.update(test_array=True,outer_edge_resolved=True,boundary_angle_rad=.103)
    return q,dict(controls=c,readouts=r),route,obs


class ReviewTests(unittest.TestCase):
    def blocked(self, *args):
        res = review(*args)
        self.assertEqual(res['action'], 'inspect_again')
        self.assertTrue(res['blocked_by'])
        self.assertIsNone(res['candidate_SI'])
        self.assertIs(res['submit'], False)
        json.dumps(res, allow_nan=False)

    def test_units_and_never_submit(self):
        for q in range(1,10):
            args = specimen(q)
            result = review(*args)
            self.assertEqual(result['action'], 'review_candidate', (q,result))
            self.assertIs(result['submit'], False)
            self.assertFalse(result['blocked_by'])
            out = result['candidate_SI']
            p = args[1]['readouts']['pixel']
            if q in (2,7,9):
                self.assertAlmostEqual(out['value'], {2:4e-6,7:200*p,9:.1}[q], places=14)
            else:
                self.assertAlmostEqual(out['x'], 10e-6+(p if q==3 else 0), places=14)
                self.assertAlmostEqual(out['y'], -2e-6-(2*p if q==3 else 0), places=14)

    def test_missing_or_stale(self):
        for q in range(1,10):
            _, state, route, obs = specimen(q)
            for k in ('fresh','visible','sharp'):
                self.blocked(q,state,route,dict(obs,**{k:1}))
            self.blocked(q,state,dict(route,action='rescan'),obs)
            self.blocked(q,state,dict(route,intent=dict(q=10-q if q!=5 else 4)),obs)
            self.blocked(q,state,route,dict(obs,state=state))
            self.blocked(q,state,route,dict(obs,q=q))
            state['controls']['stageX'] = 0
            self.blocked(q,state,route,obs)
            state['controls']['stageX'] = 10e-6
            state['readouts']['charging'] = True
            self.blocked(q,state,route,obs)
        self.blocked(True,None,None,None)

    def test_structure_or_size(self):
        for q,field in [(3,'both_tips'),(4,'full_width_break'),(5,'contact_b'),
                        (6,'bare_substrate'),(7,'intact_film'),(8,'isolated'),(9,'test_array')]:
            _,s,r,o=specimen(q)
            del o[field]
            self.blocked(q,s,r,o)
        for q in (1,3,6):
            _,s,r,o=specimen(q)
            e=r['evidence']
            if q==1:e['levels'][1]['size_px'][0]=14
            if q==3:e[0]['span_px']=14
            if q==6:e['axes_px'][0]=14
            self.blocked(q,s,r,o)

    def test_radial_pair(self):
        q,s,r,o=specimen(2)
        self.blocked(q,s,r,dict(o,crosscheck_um=4.8))
        s['controls']['detector']='etd'
        r.update(action='pair_bse',method='particle_size.radial_check',evidence=None)
        self.blocked(q,s,r,o)
        r['radial']=dict(bse_um=4,etd_um=4.1,mean_um=4.05,review=False)
        self.assertAlmostEqual(review(q,s,r,o)['candidate_SI']['value'],4.05e-6,places=14)
        r['radial']['review']=True
        self.blocked(q,s,r,o)

    def test_common_bias_not_excluded_by_repeatability(self):
        q,s,r,o=specimen(9)
        self.blocked(q,s,r,dict(o,boundary_angle_rad=.12))
        self.blocked(q,s,r,dict(o,boundary_angle_rad=float('nan')))
        d=r['evidence']['decision']
        d['sites']['falloff']['sites']=1
        self.blocked(q,s,r,o)
        del d['sites']['falloff']
        self.blocked(q,s,r,o)


if __name__ == '__main__':
    unittest.main()
