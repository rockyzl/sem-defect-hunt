"""Offline Q9 R30–37 audit from a private evidence ZIP.

Run python -B practice/validation/angle_audit.py ../SEM_Angle_Evidence.zip
Never include angles, stage positions, native image identifiers or personal
information in the returned summary. Preserve individual failed first tries.
"""
import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from statistics import median
from zipfile import ZipFile
if __package__:
    from . import angle_vote,guarded9
    from .blind_audit import classify,require,key
else:
    import angle_vote,guarded9
    from blind_audit import classify,require,key


def index(v):
    out={key(row):row for row in v}
    require(len(out)==len(v))
    return out


def check_one(run, decisions, log, answers):
    """Keep actual submissions, unsubmitted suggestions and holds distinct."""
    attempts=sorted(answers,key=lambda t:t['attempt'])
    require(0<len(attempts)==run['submissions']<=3 and
            [a['attempt'] for a in attempts]==list(range(1,len(attempts)+1)) and
            all(type(a['accepted']) is bool for a in attempts) and
            not any(a['accepted'] for a in attempts[:-1]))
    first=attempts[0]
    require(run['first_accepted'] is first['accepted'] and
            run['solved'] is attempts[-1]['accepted'] and
            run['review']=='interactive angle selection')
    require(all(key(r)==key(run) for r in [decisions,log,*attempts]))
    locked=[h['out']['candidate'] for h in decisions['helpers'] if h['helper']=='locked9']
    require(len(locked)>=1)
    initial=locked[0]
    inputs=log['options']['inputs']
    require(initial['value']==inputs['locked'] and
            initial['guard']['advisory'] is inputs['advisory'])
    guard=guarded9.review(inputs)
    joint=angle_vote.recommend(inputs)
    require(guard==log['options']['review'] and joint==log['options']['comparison'])
    require(len(log['profiles'])==3)
    base=log['profiles'][0]
    require(base['mode'] in ('hold','crest_to_tail','mid_height'))
    require(all(p['submit'] is False for p in log['profiles']))
    narrow=inputs['area_review'].startswith('narrow')
    require(narrow is run['narrow'] and run['review_hold'] is (guard['review_rad'] is None))
    require(not narrow or guard['review_rad'] is None)
    v=first['answer_SI']['value']
    sel=log['selection']
    require(v==sel['value'] and sel['r']==run['practice_run'] and sel['frame']==first['frame'])
    guesses={'primary':inputs['locked'],'review':guard['review_rad'],'area':inputs['area'],
             'vote':joint['rad'],'profile':base['hypothesis_rad'],
             'contact':inputs['contact'],'rise_to_tail':base['rise_to_tail_rad']}
    require(sel['source']==run['first_source'] and
            (sel['source']=='manual' or guesses.get(sel['source'])==v))
    require(all(g is None or type(g) in (int,float) and isfinite(g) and g>0 for g in guesses.values()))
    counter={name:classify(g,attempts)[0] for name,g in guesses.items()}
    return dict(q=9,practice_run=run['practice_run'],first=first['accepted'],solved=run['solved'],
                source=sel['source'],narrow=narrow,review_hold=run['review_hold'],
                edge_alert=inputs['advisory'],profile_mode=base['mode'],profile_pairs=base['pairs'],
                same_regime=all(t['mode']==base['mode'] for t in log['profiles']),
                outcomes=counter,matched_first=[n for n,g in guesses.items() if g==v])


def audit(archive):
    def read(n):
        return json.loads(archive.read(n+'.json'))
    runs,decisions,logs,panels=map(lambda n:index(read(n)),('runs','decision_log','review_log','panel_log'))
    subs=defaultdict(list)
    for v in read('submissions'):
        subs[key(v)].append(v)
    require(set(runs)==set(decisions)==set(logs)==set(panels)==set(subs)=={(9,i) for i in range(30,38)})
    report=[]
    matched=checked=reused=0
    for k,r in sorted(runs.items()):
        report.append(check_one(r,decisions[k],logs[k],subs[k]))
        p=panels[k]['checks']
        require([c['frame'] for c in p]==[1,2,3,4])
        for c in p:
            if c['reused'] is True:
                require(c['eligible'] is True and c['both_equal'] is None)
                reused+=1
            else:
                require(c['reused'] is False and type(c['both_equal']) is bool)
                checked+=1
                matched+=c['both_equal']
    def metric(rows):
        return dict(n=len(rows),first=sum(x['first'] for x in rows),solved=sum(x['solved'] for x in rows))
    narrow=[x for x in report if x['narrow']]
    return dict(scope='Eight official practice specimens. A reviewed first answer is one observation. '
                      'Alternate methods are constrained only by same-sample binary feedback under the '
                      '10% relative tolerance. Ambiguous does not mean accepted. All image cues share pixels.',
                all=metric(report),narrow=metric(narrow),ordinary=metric([x for x in report if not x['narrow']]),
                guard_holds=sum(x['review_hold'] for x in report),edge_alerts=sum(x['edge_alert'] for x in report),
                selections=Counter(x['source'] for x in report),
                outcomes={n:Counter(x['outcomes'][n] for x in report) for n in report[0]['outcomes']},
                panels=dict(checked=checked,matched=matched,reused=reused),
                client_first_median_s=round(median(x['first_client_s'] for x in runs.values()),3),
                server_last_frame_median_s=round(median(x['first_last_frame_server_s'] for x in runs.values()),3),
                runs=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    with ZipFile(parser.parse_args().archive) as z:
        print(json.dumps(audit(z),indent=2,allow_nan=False))
