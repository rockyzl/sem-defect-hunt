"""Exercise the offline competition policy on archived actions, without any new session.

Use three practice archives with the checked readout supplement, plus the
nine pre-start descriptions. See docs/method-index.md for the split and caveats.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import numpy as np

if __package__:
    from .competition_agent import CompetitionAgent
    from .formal_rehearsal import require
else:
    from competition_agent import CompetitionAgent
    from formal_rehearsal import require


def profiles(archive):
    by_q = {}
    with ZipFile(archive) as z:
        for path in z.namelist():
            if not path.endswith('/formal-description.json'):
                continue
            d = json.loads(z.read(path))
            agent = CompetitionAgent(d)
            agent.bind(d['id'], 'mock')
            # Stand-in only. No formal session schema was collected.
            schema = json.loads(z.read(path.replace('formal-description','schema')))
            st = json.loads(z.read(path.replace('formal-description','state')))
            st['controls'].update(d['start']['controls'])
            opening = agent.opening('mock', st, schema)
            require(opening['action']=='prepare_survey', 'unsupported opening')
            require(agent.q not in by_q, 'duplicate description')
            by_q[agent.q] = d
    require(len(by_q)==9, 'expected all tasks')
    return by_q


def state_for(row, extra, common):
    _,_,_,frame,focus,seconds,writes = extra
    ctl = dict(row['controls'], res=common['res'])
    ro = dict(stage=row['stage_m'],pixel=row['pitch_m'],charging=row['charging'],
              mag=ctl['mag'],focus=focus,beam=common['beam'],touchAlarm=common['touchAlarm'],
              scan=dict(frame=frame,frozen=common['frozen']))
    return dict(controls=ctl,readouts=ro,run=dict(time_used=seconds, actions_used=writes,
                timing='wall', attempts_used=common['attempts_used']))


def run(formal, directory):
    desc = profiles(formal)
    fixture = Path(__file__).resolve().parents[1]/'results/replay-states.json'
    snapshot = json.loads(fixture.read_text())
    states = {tuple(row[:3]):row for row in snapshot['rows']}
    events, metrics, frame_total = [], Counter(), 0
    for name in ('SEM_Practice_Evidence','SEM_First_Try_Evidence','SEM_Five_Task_Evidence'):
        with ZipFile(directory/(name+'.zip')) as z:
            rows = {(f['q'],f['practice_run'],f['frame']): f for f in json.loads(z.read('frames.json'))}
            marked, sites = {}, {}
            if 'reviews.json' in z.namelist():
                for m in json.loads(z.read('reviews.json')):
                    if 'observations' in m:
                        obs = dict(m['observations'])
                        require(obs.pop('q')==m['q'], 'annotation mismatch')
                        marked[m['q'],m['run'],m['last']] = (obs,bool(m['retrospective']))
                    if m.get('kind')=='policy':
                        for entry in m['details']['observations']:
                            if entry['frame']<=m['frame']:
                                key=(9,m['practice_run'],entry['frame'])
                                require(sites.setdefault(key,entry['site'])==entry['site'], 'ambiguous pillar')
            labels = {(s['q'],s['practice_run']):s for s in json.loads(z.read('submissions.json'))
                      if s['attempt']==1}
            for q,n in sorted(labels):
                keys = sorted(k for k in states if k[:2]==(q,n))
                if not keys:
                    continue
                agent = CompetitionAgent(desc[q])
                agent.bind(agent.cid, 'recording')
                annotation = 'assumed visual flags'
                for key in keys:
                    f = rows[key]
                    native = z.read(f['file'])
                    require(hashlib.sha256(native).hexdigest()==f['sha256'], 'image mismatch')
                    with Image.open(io.BytesIO(native)) as im:
                        a = np.array(im)
                    state = state_for(f,states[key],snapshot['common'])
                    # Test interface and numerical gates only. These aren't new model judgments.
                    obs = dict(visible=True, sharp=True)
                    obs.update({3:dict(pad_interior=True,both_tips=True),6:dict(bare_substrate=True),
                                7:dict(intact_film=True),9:dict(test_array=True,outer_edge_resolved=True)
                                }.get(q,{}))
                    if key in marked:
                        obs, retro = marked[key]
                        annotation = 'retrospective marks' if retro else 'saved marks'
                    out = agent.observe('recording',a,state,fresh=True,site=sites.get(key),observations=obs)
                    require(not out['submit'], 'unexpected submission')
                    frame_total += 1
                label = labels[q,n]
                require(keys[-1][-1]==label['frame'], 'not the first submission frame')
                candidate = out.get('candidate_SI')
                ok = label['accepted']
                metrics['previously_accepted' if ok else 'previously_rejected'] += 1
                status = 'candidate' if candidate is not None else 'withheld'
                metrics[status] += 1
                metrics[status+('_accepted' if ok else '_rejected')] += 1
                e = dict(q=q,practice_run=n,annotation=annotation,action=out['action'],
                         blocked_by=out.get('review',{}).get('blocked_by') or [],
                         old_first_accepted=ok)
                if candidate is None:
                    e['next_check'] = out.get('next_check')
                    plan = out.get('recovery',{})
                    if 'prior' in plan:
                        e['prior_bse'] = plan['prior']['status']
                    if 'paired_sites' in plan:
                        e['paired_sites'] = plan['paired_sites']
                if candidate is not None:
                    old = label['answer_SI']
                    require(candidate.keys()==old.keys(),'answer format mismatch')
                    e['matches_previous_to_roundoff'] = all(
                        abs(val-old[k]) <= 1e-12 for k,val in candidate.items())
                    metrics['matches_previous_to_roundoff'] += int(e['matches_previous_to_roundoff'])
                    if 'value' in old:
                        e['change_vs_prior_percent'] = round(100*(candidate['value']/old['value']-1),5)
                elif out.get('method')=='charging_check':
                    e['blocked_by']=['charging']
                elif out['action']=='identify_site':
                    e['blocked_by']=['missing_site_labels']
                elif not e['blocked_by'] and out.get('method')=='angle_policy.resolve':
                    e['blocked_by']=[out['evidence']['decision']['reason']]
                events.append(e)
    require(frame_total==len(states) and len(events)==28,'incomplete rehearsal')
    return dict(scope='Recorded trajectories, no real actions or earned points. Only the last pre-first-answer frame is evaluated.',
                limits='Archived Q4/5/8 marks (two retrospective), other visual flags assumed true. No new visual model judgments. No hidden ground truth. No simulated recovery.',
                opening='Formal controls with practice schema and stand-in readouts, separate from practice replay',
                opening_checks=len(desc),frames=frame_total,runs=len(events),counts=dict(metrics),events=events)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal', type=Path)
    parser.add_argument('directory', type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.formal,args.directory), indent=2, allow_nan=False))
