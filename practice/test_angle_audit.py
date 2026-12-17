import unittest
if __package__:
    from .validation import angle_audit as audit
else:
    from validation import angle_audit as audit


def sample():
    tag=dict(q=9,practice_run=30)
    inputs=dict(locked=None,contact=.052,outer=.098,area=.086,falloff=None,n_edges=6,n_outer=6,
                area_review='narrow or halo, independent view required',advisory=True)
    base=dict(mode='crest_to_tail',pairs=3,hypothesis_rad=.079,rise_to_tail_rad=.098,submit=False)
    options=dict(inputs=inputs,review=audit.guarded9.review(inputs),comparison=audit.angle_vote.recommend(inputs))
    trace=dict(**tag,options=options,selection=dict(r=30,source='profile',frame=17,value=.079),
               profiles=[base.copy() for _ in range(3)])
    d=dict(**tag,helpers=[dict(helper='locked9',out={'candidate':dict(value=None,guard=dict(advisory=True))})])
    r=dict(**tag,review='interactive angle selection',first_accepted=True,solved=True,
           submissions=1,first_source='profile',narrow=True,review_hold=True)
    a=[dict(**tag,attempt=1,answer_SI=dict(value=.079),feedback='correct',accepted=True,frame=17)]
    return r,d,trace,a


class AuditTest(unittest.TestCase):
    def test_incompatible_intervals(self):
        r=audit.check_one(*sample())
        self.assertTrue(r['first'])
        self.assertEqual(r['outcomes'],dict(primary='abstained',review='abstained',area='ambiguous',
                                           vote='abstained',profile='pass',contact='fail',rise_to_tail='fail'))

    def test_cannot_relabel_source(self):
        r,d,t,a=sample()
        t['selection']['source']=r['first_source']='area'
        with self.assertRaises(ValueError):
            audit.check_one(r,d,t,a)

    def test_no_override_after_failure(self):
        r,d,t,a=sample()
        a[0].update(feedback='value out of tolerance',accepted=False)
        a.append(dict(a[0],attempt=2,answer_SI={'value':.1},accepted=True,feedback='correct'))
        r.update(first_accepted=False,submissions=2)
        row=audit.check_one(r,d,t,a)
        self.assertTrue(row['solved'] and not row['first'])
        self.assertEqual(row['outcomes']['profile'],'fail')

    def test_all_profile_decisions_are_nonbinding(self):
        r,d,t,a=sample()
        t['profiles'][0]['submit']=True
        with self.assertRaises(ValueError):
            audit.check_one(r,d,t,a)

    def test_ordinary(self):
        x=dict(area=.2,locked=.19,outer=.21,area_review='cross-check only',n_edges=6)
        self.assertAlmostEqual(audit.angle_vote.recommend(x)['rad'],2*.2*.19/(.2+.19),places=6)
        self.assertIsNone(audit.angle_vote.recommend(dict(x,outer=.25))['rad'])
        self.assertIsNone(audit.angle_vote.recommend(dict(x,area=True))['rad'])
