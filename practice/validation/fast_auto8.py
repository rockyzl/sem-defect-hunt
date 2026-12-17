"""Interleaved offline benchmark of automatic8.plan with and without a pool.

OPENBLAS_NUM_THREADS=1 python -B practice/validation/fast_auto8.py local/series/all
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import automatic8
else:
    import automatic8


def compare(root, repeats=4):
    if repeats < 2 or repeats % 2:
        raise ValueError('Use an even number of paired repetitions')
    times = {i:{'serial':[], 'parallel':[]} for i in range(17,21)}
    predictions = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(repeats):
            for i, obs in times.items():
                order = list(obs)
                if (i+j) % 2:
                    order.reverse()
                for mode in order:
                    r, pixel = automatic8.replay(root/f'q8r{i}', i,
                                                 pool=pool if mode=='parallel' else None)
                    if r['commands_matched'] != 4 or pixel is None:
                        raise ValueError('Replay diverged or held')
                    output = (r['route'], pixel)
                    if predictions.setdefault(i, output) != output:
                        raise ValueError('Replay changed route or candidate')
                    obs[mode].append(r['replay_ms'])
    rows = []
    for i, obs in times.items():
        submitted, verdict = automatic8._first(root/f'q8r{i}')
        route, pixel = predictions[i]
        if submitted['last'] != 13 or submitted['pixel'] != pixel:
            raise ValueError('Candidate differs from first submission')
        rows.append(dict(run=i, route=route, commands_matched=4, first_pixel_matched=True,
                         first_accepted=verdict, timings_ms=obs,
                         serial_ms=median(obs['serial']), parallel_ms=median(obs['parallel'])))
    summary = {k:round(median(r[k] for r in rows),2) for k in ('serial_ms','parallel_ms')}
    return dict(scope='Same four archived Q8 trials. Each pair alternates order across runs and repeats. '
                      'All paths matched four logged commands and the same first pixel before grading.',
                limits='Local prefix replay includes PNG decode, excludes imports, acquisition, '
                       'instrument control and network. Shared host load affects duration. '
                       'Repeated replays add no new accuracy evidence.',
                repeats_per_mode=repeats, workers=4, median_of_run_medians=summary,
                runs=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(compare(args.root,args.repeats),indent=2,allow_nan=False))
