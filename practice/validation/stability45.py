"""Final-view perturbation replay. From sem-defect-hunt run
python -B practice/validation/stability45.py > results/stability45.json

Only scans.json, frames.json and the final two image files per run are read.
These are correlated sensitivity probes conditional on a fixed acquisition.
No ground truth, submission records, server access or new scored trials.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter, shift

if __package__:
    from . import quick4, quick5
    from .fast import decode
else:
    import quick4, quick5
    from fast import decode

TOL_UM = 0.6
OFFSET_UM = 0.72
MILD = ('contrast90', 'contrast110', 'blur1', 'noise2', 'combined')
FAULT = ('last_shift', 'both_shift')
PAIRS = {4: [(5000, 'etd'), (4550, 'etd')], 5: [(2450, 'bse'), (2760, 'etd')]}
ROOT = Path(__file__).resolve().parents[3]


def perturb(a, row, mode, is_last):
    if mode not in MILD + FAULT:
        raise ValueError('Unknown probe')
    x = a.astype(float)
    if mode in FAULT:
        if mode == 'both_shift' or is_last:
            # Deliberately stale image registration. Each magnification receives
            # the same physical offset along x, not the same number of pixels.
            x = shift(x, (0, OFFSET_UM / row['pitch']), order=1, mode='nearest')
    else:
        if mode in ('contrast90', 'contrast110', 'combined'):
            mean = x.mean()
            x = (x - mean) * (1.1 if mode == 'contrast110' else .9) + mean
        if mode in ('blur1', 'combined'):
            x = gaussian_filter(x, 1.)
        if mode in ('noise2', 'combined'):
            seed = [1217, row['n'], row['r'], row['frame']]
            x += np.random.default_rng(seed).normal(0., .02 * 65535., x.shape)
    return np.clip(np.rint(x), 0, 65535).astype(np.uint16)


def views(archive):
    with ZipFile(archive) as z:
        frames = {(f['q'], f['practice_run'], f['frame']): f
                  for f in json.loads(z.read('frames.json'))}
        rows = {}
        for row in json.loads(z.read('scans.json')):
            if row['n'] in PAIRS:
                rows.setdefault((row['n'], row['r']), []).append(row)
        for (q, run), ts in sorted(rows.items()):
            ts.sort(key=lambda t: t['frame'])
            if [t['frame'] for t in ts] != list(range(11 if q == 4 else 12)):
                raise ValueError('Unexpected view sequence')
            if [(r['mag'], r['det']) for r in ts[-2:]] != PAIRS[q]:
                raise ValueError('Unexpected final views')
            data = {}
            for t in ts[-2:]:
                f = frames[q, run, t['frame']]
                raw = z.read(f['file'])
                if (f['charging'] or hashlib.sha256(raw).hexdigest() != f['sha256']
                        or abs(f['pitch_m'] * 1e6 - t['pitch']) > 1e-8):
                    raise ValueError('Unusable final image')
                data[t['frame']] = decode(raw)
            yield q, run, ts, data


def candidate(q, ts, images):
    """Use exactly the existing dual-view verifier. Never store coordinates."""
    if q == 4:
        class Cache:
            @staticmethod
            def wire_gaps(row):
                return quick4.find_gaps(images[row['frame']].astype(float)/256., row)
        decision = quick4.verify(None, ts, ts[-2:], [], cache=Cache())
    elif q == 5:
        try:
            decision = quick5.plan_rows(ts, images.__getitem__)
        except ValueError:
            return None
    else:
        raise ValueError('Unexpected task')
    return decision.get('pixel')


def measure(reference, result, pitch):
    if result is None:
        return {'outcome': 'hold'}
    drift = math.dist(reference, result)*pitch
    if not math.isfinite(drift) or pitch <= 0:
        raise ValueError('Invalid drift')
    return dict(outcome='large_drift' if drift > TOL_UM else 'within_one_tolerance',
                drift_um=round(drift, 7), fraction=round(drift/TOL_UM, 7))


def probe(q, run, ts, images):
    ref = candidate(q, ts, images)
    if ref is None:
        raise ValueError('Original final-view candidate unavailable')
    samples = {}
    for mode in MILD+FAULT:
        altered = {t['frame']: perturb(images[t['frame']], t, mode, t is ts[-1])
                   for t in ts[-2:]}
        samples[mode] = measure(ref, candidate(q, ts, altered), ts[-1]['pitch'])
    return dict(q=q, run=run, samples=samples)


def group(rows, modes):
    values = [r['samples'][mode] for r in rows for mode in modes]
    counts = Counter(v['outcome'] for v in values)
    ratios = [v['fraction'] for v in values if 'fraction' in v]
    return dict(probes=len(values), holds=counts['hold'], candidates=len(ratios),
                large_drift=counts['large_drift'],
                specimens_with_hold=sum(any(r['samples'][m]['outcome']=='hold'
                                             for m in modes) for r in rows),
                max_fraction=max(ratios, default=None))


def main():
    cases = []
    for name in ('Validation', 'Followup'):
        cases.extend(probe(*v) for v in views(ROOT / f'SEM_{name}_Evidence.zip'))
    if (len(cases) != 12 or {(r['q'],r['run']) for r in cases} !=
            {(4,r) for r in range(9,15)} | {(5,r) for r in range(6,12)}):
        raise ValueError('Unexpected sample set')
    summary = {}
    for q in (4,5):
        rows = [r for r in cases if r['q']==q]
        summary[q] = dict(specimens=len(rows), mild=group(rows, MILD),
                          conditions={m:group(rows, (m,)) for m in MILD+FAULT})
    return dict(scope='Fixed final image pair, observations relative to original verifier output only. No truth or server verdict inference. Q5 visual contact review is excluded.',
                conditions='Both images, contrast around own mean 0.9 or 1.1, Gaussian blur sigma 1 pixel, independent Gaussian noise sigma 2% full scale. Combined uses 0.9 contrast then blur then the same noise. One seed per frame.',
                faults='Artificial +0.72 um horizontal pixel offset in the last image or both images with unchanged stage metadata. This tests detection of registration faults, not their prevalence.',
                tolerance_um=TOL_UM, large_drift='Displacement from original strictly greater than one tolerance. Holds have no displacement.',
                summary=summary, runs=cases)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, allow_nan=False))
