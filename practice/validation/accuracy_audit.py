"""Analyze the reviewed Q8/Q9 validation batch without exporting guesses or truth.

Run from sem-defect-hunt with python practice/validation/accuracy_audit.py
../SEM_Accuracy_Evidence.zip > results/accuracy-audit.json
"""
import argparse
import json
import statistics
from collections import Counter,defaultdict
from zipfile import ZipFile
if __package__:
    from .blind_audit import require,classify,key
    from .review9 import advise
else:
    from blind_audit import require,classify,key
    from review9 import advise


def group(records):
    by_key={key(r):r for r in records}
    require(len(by_key)==len(records))
    return by_key


def replay(z):
    def load(k):
        return json.loads(z.read(k+'.json'))
    runs,logs,panels,times,extra=map(lambda k:group(load(k)),
        ('runs','decision_log','panel_log','timing','review_log'))
    eight={(8,i) for i in range(17,21)}
    nine={(9,i) for i in range(22,30)}
    require(set(runs)==set(logs)==set(panels)==set(times)==eight|nine and set(extra)==nine)
    ans=defaultdict(list)
    for s in load('submissions'):
        ans[key(s)].append(s)
    require(set(ans)==set(runs))
    output=[]
    audited=matched=skipped=0
    for k,t in sorted(runs.items()):
        q,r=k
        actual=sorted(ans[k],key=lambda s:s['attempt'])
        require(1<=len(actual)==t['submissions']<=3 and
                [a['attempt'] for a in actual]==list(range(1,len(actual)+1)))
        require(t['solved'] is actual[-1]['accepted'] and
                not any(a['accepted'] for a in actual[:-1]) and
                t['first_accepted'] is actual[0]['accepted'])
        p=panels[k]['checks']
        require(len(p)==4 and [x['frame'] for x in p]==[1,2,3,4])
        require(all((x['reused'] is False and type(x['both_equal']) is bool) or
                    (x['reused'] is True and x['eligible'] is True and x['both_equal'] is None)
                    for x in p))
        used=sum(x['reused'] for x in p)
        require(used==t['panel_reused'] and t['panel_comparisons']==len(p)-used)
        audited+=len(p)-used
        matched+=sum(x['both_equal'] is True for x in p)
        skipped+=used
        row=dict(q=q,practice_run=r,first=t['first_accepted'],solved=t['solved'],
                 reads_skipped=used,requests_through_first=times[k]['requests'])
        outputs=logs[k]['helpers']
        if q==8:
            rescue=[x['out'] for x in outputs if x['helper']=='fallback8']
            require(t['fallback8']==any(a.get('action')=='reimage' for a in rescue))
            row.update(automatic=t['review']=='automatic',backup_used=t['fallback8'])
        else:
            original=next(x['out']['candidate'] for x in outputs if x['helper']=='locked9')
            data=extra[k]
            x=data['readings']
            require(x['locked']==original['value'] and x['advisory']==original['guard']['advisory'])
            sent=actual[0]['answer_SI']['value']
            row.update(edge_alert=x['advisory'],unchanged=sent==x['locked'],
                       edge=classify(x['locked'],actual)[0],area=classify(x['area'],actual)[0],
                       narrow=x['area_review'].startswith('narrow'),tilted_frames=t['tilted_frames'])
            if r>=24:
                candidate=advise(x)
                require(candidate==data['review'])
                row.update(route=candidate['route'],secondary=classify(candidate['review_rad'],actual)[0])
            if t['tilted_frames']:
                v=data['tilt']['views']
                require(len(v)==t['tilted_frames'])
                row['tilt_holds']=sum(a['status']=='hold' for a in v)
        output.append(row)
    nine_rows=[t for t in output if t['q']==9]
    latency=[]
    for q in [8,9]:
        pool=[t for t in runs.values() if t['q']==q]
        latency.append(dict(q=q,client_median=round(statistics.median(x['first_client_s'] for x in pool),3),
                         server_at_last_frame_median=round(statistics.median(x['first_last_frame_server_s'] for x in pool),3)))
    return dict(scope='Q8 autonomous, Q9 interactive. Secondary aid checked only from R24. '
                      'Ambiguous means binary feedback does not determine acceptance. '
                      'Reused reads have no live comparison. No causal time savings estimated.',
                first=sum(r['first'] for r in output),final=sum(r['solved'] for r in output),
                panels=dict(skipped=skipped,matched=matched,compared=audited),
                timing=latency,
                q9=dict(unchanged=sum(x['unchanged'] for x in nine_rows),
                        alerts=sum(x['edge_alert'] for x in nine_rows),
                        counters={m:dict(Counter(x[m] for x in nine_rows if m in x))
                                  for m in ('edge','area','secondary')}),
                runs=output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    with ZipFile(p.parse_args().archive) as archive:
        print(json.dumps(replay(archive),allow_nan=False,indent=2))
