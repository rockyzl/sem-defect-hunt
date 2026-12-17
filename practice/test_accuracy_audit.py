import unittest
from io import BytesIO
from zipfile import ZipFile
import json

if __package__:
    from .validation.accuracy_audit import replay
    from .validation.review9 import advise
else:
    from validation.accuracy_audit import replay
    from validation.review9 import advise


def example():
    data={k:[] for k in ('runs','decision_log','panel_log','timing','review_log','submissions')}
    for q,start,count in [(8,17,4),(9,22,8)]:
        for r in range(start,start+count):
            base=dict(q=q,practice_run=r)
            reads=r>start
            fallback=q==8 and r==20
            data['runs'].append(dict(**base,review='automatic' if q==8 else 'interactive angle selection',
                first_accepted=True,solved=True,submissions=1,panel_reused=4 if reads else 0,
                panel_comparisons=0 if reads else 4,fallback8=fallback,first_client_s=70,
                first_last_frame_server_s=28,tilted_frames=0))
            data['panel_log'].append(dict(**base,checks=[
                dict(frame=j,reused=reads,eligible=True,both_equal=None if reads else True)
                for j in range(1,5)]))
            data['timing'].append(dict(**base,requests=60))
            calls=[dict(helper='fallback8',out=dict(action='reimage'))] if fallback else []
            if q==9:
                calls.append(dict(helper='locked9',out=dict(candidate=dict(value=.18,guard=dict(advisory=False)))))
                metrics=dict(locked=.18,area=.17,outer=.19,n_outer=0,n_edges=6,
                             advisory=False,area_review='cross-check only')
                data['review_log'].append(dict(**base,readings=metrics,review=advise(metrics) if r>=24 else None))
            data['decision_log'].append(dict(**base,helpers=calls))
            data['submissions'].append(dict(**base,attempt=1,accepted=True,feedback='correct',answer_SI={'value':.18}))
    return data


def run_on(tables):
    b=BytesIO()
    with ZipFile(b,'w') as z:
        for name,content in tables.items():
            z.writestr(name+'.json',json.dumps(content))
    with ZipFile(b) as z:
        return replay(z)


class AccuracyAuditTest(unittest.TestCase):
    def test_no_future_verdict(self):
        a=run_on(example())
        self.assertEqual(a['panels'],dict(skipped=40,matched=8,compared=8))
        self.assertEqual(a['q9']['counters']['secondary'],{'pass':6})
        self.assertEqual(a['q9']['counters']['area'],{'ambiguous':8})
        self.assertNotIn('answer_SI',json.dumps(a))

    def test_no_unchecked_reuse(self):
        data=example()
        data['panel_log'][1]['checks'][0]['eligible']=False
        with self.assertRaises(ValueError):
            run_on(data)

    def test_review_changes_rejected(self):
        data=example()
        data['review_log'][-1]['review']['review_rad']=.2
        with self.assertRaises(ValueError):
            run_on(data)

    def test_backfill_cannot_override_first(self):
        data=example()
        data['runs'][-1]['first_accepted']=False
        with self.assertRaises(ValueError):
            run_on(data)
