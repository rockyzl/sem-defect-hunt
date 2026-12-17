"""Compare the fused F12–17 computation to pre-answer decisions, Q9 R30–37.

OPENBLAS_NUM_THREADS=1 python -B practice/validation/verify_angle.py local/series/all --last 37
Only the initial six native scans and recorded pre-answer diagnostics are used.
The narrow comparison uses fine.json[0], the locked 2.4 nm smoothing scale.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import perf_counter

if __package__:
    from . import fast_angle
else:
    import fast_angle


def _stored(folder):
    def path(name):
        p = folder / name
        if p.is_symlink() or not p.is_file():
            raise ValueError('Missing diagnostic')
        return p

    def load(name):
        return json.loads(path(name + '.json').read_text())

    with path('checks.jsonl').open() as stream:
        primary = next(item['out'] for item in map(json.loads, stream)
                       if item['helper'] == 'locked9')
    options = load('options')
    return dict(primary=primary, metrics=load('independent'), guard=load('crosscheck'),
                vote=options['comparison'], narrow=load('fine')[0],
                guard_copy=options['review'], metrics_copy=options['inputs'])


def _packed(result):
    report = result['report']
    primary = dict(candidate=result['primary'], review_rad=report['review_rad'],
                   observations=report['summary'], issues=report['reasons'])
    return dict(primary=primary, metrics=result['metrics'], guard=result['guard'],
                vote=result['vote'], narrow=result['narrow'],
                guard_copy=result['guard'], metrics_copy=result['metrics'])


def verify(root, last):
    if type(last) is not int or not 30 <= last <= 37:
        raise ValueError('Expected last practice run from 30 to 37')
    timings = []
    fields = ('primary','metrics','guard','vote','narrow','guard_copy','metrics_copy')
    matches = dict.fromkeys(fields,0)
    failed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for run in range(30,last+1):
            start = perf_counter()
            result = fast_angle.inspect(root,run,pool)
            timings.append((perf_counter()-start)*1000)
            if 'hold' in result or result['submit'] is not False:
                raise ValueError(f'Unsupported scan at run {run}')
            actual = _packed(result)
            reference = _stored(root/f'q9r{run}')
            def encode(obj):
                return json.dumps(obj,allow_nan=False,sort_keys=True)
            same = {key:encode(actual[key]) == encode(reference[key]) for key in fields}
            failed += int(not all(same.values()))
            for key in fields:
                matches[key] += int(same[key])
    return dict(scope='Offline Q9 practice F12-17 against logged pre-answer diagnostics. '
                      'Narrow scale 2.4 nm only. Equality does not measure accuracy.',
                first=30,last=last,runs=len(timings),frames=6*len(timings),
                workers=4,exact_matches=matches,all_fields_matched=len(timings)-failed,
                all_equal=failed==0,
                timing='One pass per run including metadata and PNG decoding. '
                       'Excludes imports, scanning, communication and grading.',
                median_local_ms=round(median(timings),2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--last',type=int,default=37)
    args=parser.parse_args()
    report=verify(args.root,args.last)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report['all_equal']:
        raise SystemExit(1)
