"""Replay recorded first-decision images at their original stop point.

The offline reader exposes no answers to the image routines. The report only
compares against the logged submission after making an independent prediction.
The operator's Q9 decisions are kept separate from the diagnostic estimate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import quick2367
import quick4
import quick5
import quick8
import read9
from live_controls import translate


def decide(q, n, root, ts):
    folder = root / f'q{q}r{n}'
    if q == 4:
        return quick4.plan(folder, ts)
    if q == 5:
        quick5.HERE = root
        return quick5.plan(n)
    if q == 8:
        return quick8.plan(folder,ts)
    if q == 9:
        read9.ROOT = root
        r = read9.inspect(n)
        return dict(operator=True, paired=len(r['paired_sites']),
                    diagnostic=r['review_rad'] is not None, warnings=r['reasons'])
    quick2367.ROOT = root
    return quick2367.propose(q,quick2367.history(q,n))


def prepare(z, root, q, n, frames, commands, stop):
    folder=root/f'q{q}r{n}'
    folder.mkdir()
    series=[]
    states=[]
    for i in range(stop+1):
        f=frames[q,n,i]
        raw=z.read(f['file'])
        h=hashlib.sha256(raw).hexdigest()
        if h!=f['sha256']:
            raise ValueError('Frame digest mismatch')
        name='scan-'+h[:32]+'.png'
        path=folder/name
        path.write_bytes(raw)
        # The exporter verifies beam, scan completion, alarm and native format.
        c=dict(f['controls'],res='1024x768')
        r=dict(beam=True,touchAlarm=False,mag=c['mag'],pixel=f['pitch_m'],
               charging=f['charging'],scan=dict(frame=f['scan_frame'],frozen=False),
               stage=f['stage_m'])
        states.append(dict(controls=c,readouts=r))
        path.with_suffix('.json').write_text(json.dumps(states[-1]))
        series.append(dict(commands[q,n,i],image=name))
    (folder/'trace.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in series))
    return series,states


def compare(p, state, answer):
    if p.get('operator'):
        return dict(kind='operator',**p)
    if 'value' in p:
        guess=dict(value=p['value']*1e-6)
    elif 'pixel' in p or 'x' in p:
        guess=translate(dict(action='submit',**{k:p[k] for k in ('pixel','x','y') if k in p}),state)
    else:
        return dict(kind='hold',reason=p.get('hold',p.get('reason')))
    same=guess.keys()==answer.keys() and all(
        math.isclose(answer[k],v,rel_tol=1e-10,abs_tol=1e-12) for k,v in guess.items())
    report=dict(kind='estimate',matches_actual_first=same)
    if not same and set(guess)=={'x','y'}:
        report['distance_from_actual_um']=round(1e6*math.hypot(
            *(guess[k]-answer[k] for k in ('x','y'))),6)
    return report


def replay(archive):
    results=[]
    with ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name+'.json'))
        frames={(f['q'],f['practice_run'],f['frame']):f for f in read('frames')}
        cmds={(f['n'],f['r'],f['frame']):f for f in read('scans')}
        answers={(f['q'],f['practice_run']):f for f in read('submissions') if f['attempt']==1}
        for (q,n),a in sorted(answers.items()):
            with TemporaryDirectory() as tmp:
                ts,states=prepare(z,Path(tmp),q,n,frames,cmds,a['frame'])
                pred=decide(q,n,Path(tmp),ts)
                results.append(dict(q=q,run=n,actual_first_accepted=a['accepted'],
                                    **compare(pred,states,a['answer_SI'])))
    return dict(scope='Last pre-first-answer frame with prior scan history. No new scoring. Q9 remains interactive.',
                count=len(results),matches=sum(x.get('matches_actual_first',False) for x in results),
                operator=sum(x['kind']=='operator' for x in results),runs=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    print(json.dumps(replay(parser.parse_args().archive),ensure_ascii=False,indent=2,allow_nan=False))
