"""Compare warm planners on identical recorded prefixes. Never call a server."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from fast import FastPlanner, STOPS, quick4, quick5, quick8
from replay import compare


def original(q, run, path, rows):
    if q == 4:
        return quick4.plan(path, rows)
    if q == 8:
        return quick8.plan(path, rows)
    prev = quick5.HERE
    try:
        quick5.HERE = path.parent
        return quick5.plan(run)
    finally:
        quick5.HERE = prev


def measure(q, run, rows, images, reverse):
    elapsed = [0., 0.]
    outputs = [[], []]
    with TemporaryDirectory() as tmp, FastPlanner(q, run) as planner:
        path = Path(tmp) / f'q{q}r{run}'
        path.mkdir()
        start = 0
        for stop in STOPS[q]:
            with (path/'trace.jsonl').open('a') as f:
                for i in range(start,stop):
                    (path / rows[i]['image']).write_bytes(images[i])
                    print(json.dumps(rows[i]),file=f)
            for mode in ((1,0) if reverse else (0,1)):
                t0 = perf_counter()
                if mode == 1:
                    for i in range(start,stop):
                        planner.append(rows[i], images[i])
                    result = planner.plan()
                else:
                    try:
                        result = original(q, run, path, rows[:stop])
                    except (ValueError, OSError, IndexError, KeyError, TypeError) as e:
                        result = dict(hold=str(e))
                elapsed[mode] += (perf_counter() - t0)*1000
                outputs[mode].append(result)
            start = stop
            if 'hold' in outputs[0][-1] or 'hold' in outputs[1][-1]:
                break
    return elapsed, outputs


def summarize(rows):
    a, b = np.array([pair for r in rows for pair in r['ms']]).T
    def stats(v):
        return dict(median_ms=round(float(np.median(v)), 2),
                    p95_ms=round(float(np.percentile(v,95)), 2))
    return dict(specimens=len(rows), timed_pairs=len(a), original=stats(a), fast=stats(b),
                speedup_median=round(float(np.median(a)/np.median(b)), 2),
                identical_paths=sum(r['identical'] for r in rows),
                matches_logged_first=sum(r['logged_match'] for r in rows),
                accepted_logged_first=sum(r['accepted'] for r in rows))


def benchmark(archive,repeats=3):
    samples=[]
    with ZipFile(archive) as z:
        def data(name):
            return json.loads(z.read(name+'.json'))
        records={(r['n'],r['r'],r['frame']):r for r in data('scans') if r['n'] in STOPS}
        frames={(f['q'],f['practice_run'],f['frame']):f for f in data('frames')}
        for q,run in sorted({k[:2] for k in records}):
            rows,images,states=[],[],[]
            for i in range(STOPS[q][-1]):
                f = frames[q,run,i]
                png = z.read(f['file'])
                if hashlib.sha256(png).hexdigest() != f['sha256']:
                    raise ValueError('Damaged frame')
                rows.append(dict(records[q,run,i],image=f'f{i}.png'))
                images.append(png)
                states.append(dict(controls=dict(f['controls'],res='1024x768'),
                            readouts=dict(beam=True,touchAlarm=False,mag=f['controls']['mag'],
                            pixel=f['pitch_m'],charging=f['charging'],stage=f['stage_m'],
                            scan=dict(frame=f['scan_frame'],frozen=False))))
            timings=[]
            reference=None
            identical=True
            for j in range(repeats):
                elapsed, (baseline, fast) = measure(q,run,rows,images,(run+j)%2)
                if reference is None:
                    reference=baseline
                identical &= reference == baseline == fast
                timings.append([round(t,3) for t in elapsed])
            samples.append(dict(q=q,run=run,identical=identical,ms=timings,
                                pred=fast[-1],states=states))
        # Predictions are complete before the first read of historical answers.
        answers={(r['q'],r['practice_run']):r for r in data('submissions') if r['attempt']==1}
        for s in samples:
            a = answers[s['q'],s['run']]
            pred, states=s.pop('pred'),s.pop('states')
            s['logged_match']=a['frame']==len(states)-1 and compare(
                pred,states,a['answer_SI']).get('matches_actual_first',False)
            s['accepted']=a['accepted']
    return dict(scope='Warm offline image planning after calibration. Includes native PNG decode and all planning stages. Excludes acquisition, transport, saving images, submission and process imports. No new scores.',
                archive=Path(archive).name, repeats=repeats, workers=4,
                ms_order=['original','fast'], by_task={str(q):summarize(
                    [s for s in samples if s['q']==q]) for q in sorted({s['q'] for s in samples})},
                runs=samples)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1:
        p.error('repeats must be positive')
    report=benchmark(args.archive,args.repeats)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report['runs'] or not all(r['identical'] for r in report['runs']):
        raise SystemExit(1)
