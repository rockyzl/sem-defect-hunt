"""Fixed-view sensitivity analysis on the 12 archived Q2, Q3, Q6, Q7 specimens.

From sem-defect-hunt run
python -B practice/validation/stability2367.py ../SEM_Validation_Evidence.zip

Read only scans, frame metadata and native pixels. Test the final decision
on the archived sequence, holding acquisition fixed. No truth or submissions.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from . import quick2367 as planner
else:
    import quick2367 as planner


RUNS = {2: (8, 9, 10), 3: (5, 6, 7), 6: (5, 6, 7), 7: (5, 6, 7)}
MODES = ('contrast90', 'contrast110', 'blur1', 'noise2')
LOCATION_UM = {3: 1.5, 6: 3.}
RELATIVE = {2: .04, 7: .03}
SEED = 20261217


def perturb(image, mode, key):
    """Single deterministic transform. The noise seed is distinct per frame."""
    a = image.astype(np.float64)
    if mode in ('contrast90', 'contrast110'):
        gain = .9 if mode == 'contrast90' else 1.1
        a = a*gain + (1-gain)*a.mean()
    elif mode == 'blur1':
        a = gaussian_filter(a, 1., mode='reflect')
    elif mode == 'noise2':
        rng = np.random.default_rng([SEED, *key])
        a += rng.normal(0., .02*65535, a.shape)
    else:
        raise ValueError('Unknown transform')
    return np.clip(np.rint(a), 0, 65535).astype(np.uint16)


def drift(q, original, changed, pitch_um):
    if q in LOCATION_UM:
        return math.dist(original['pixel'], changed['pixel'])*pitch_um/LOCATION_UM[q]
    return abs(changed['value']/original['value']-1)/RELATIVE[q]


def read_sequence(z, root, frames, scans, q, run):
    """Reconstruct the native inputs for the existing geometry validator."""
    folder = root / f'q{q}r{run}'
    folder.mkdir()
    subset = [row for row in frames if row['q'] == q and row['practice_run'] == run]
    # All 12 specimens have one submission each, at the final recorded frame.
    expected = {2:4, 3:2, 6:3, 7:2}
    if sorted(f['frame'] for f in subset) != list(range(expected[q])):
        raise ValueError('Unexpected sequence length')
    with (folder/'trace.jsonl').open('w') as trace:
        for f in sorted(subset, key=lambda t:t['frame']):
            raw = z.read(f['file'])
            h = sha256(raw).hexdigest()
            if h != f['sha256']:
                raise ValueError('Frame integrity check failed')
            path = folder / ('scan-'+h[:32]+'.png')
            path.write_bytes(raw)
            # The archive exporter validates beam, alarm, freeze state and native resolution.
            controls = dict(f['controls'], res='1024x768')
            rr = dict(beam=True,touchAlarm=False,mag=controls['mag'],pixel=f['pitch_m'],
                      charging=f['charging'],scan=dict(frame=f['scan_frame'],frozen=False),
                      stage=f['stage_m'])
            path.with_suffix('.json').write_text(json.dumps(dict(controls=controls,readouts=rr)))
            print(json.dumps(dict(scans[q,run,f['frame']],image=path.name)),file=trace)
    with patch.object(planner, 'ROOT', root):
        return planner.history(q, run)


def compare(q, run, sequence):
    reference = planner.propose(q, sequence)
    if ('pixel' if q in LOCATION_UM else 'value') not in reference:
        raise ValueError('No valid baseline estimate')
    pitch_um = planner.pitch(sequence[-1])
    raw_pixels = planner.pixels
    indexes = {id(f): i for i,f in enumerate(sequence)}
    changes = {}
    for mode in MODES:
        def pixels(frame):
            a = perturb(raw_pixels(frame), mode, (q,run,indexes[id(frame)]))
            if not np.all(a.any(axis=1)):
                raise ValueError('Incomplete transformed frame')
            return a
        try:
            with patch.object(planner, 'pixels', pixels):
                proposal = planner.propose(q, sequence)
        except ValueError:
            changes[mode] = dict(status='hold', reason='measurement_rejected')
            continue
        if 'hold' in proposal:
            changes[mode] = dict(status='hold', reason=proposal['hold'])
        elif 'scans' in proposal:
            changes[mode] = dict(status='rescan', reason=proposal['reason'])
        else:
            delta = drift(q, reference, proposal, pitch_um)
            if not math.isfinite(delta):
                raise ValueError('Non-finite drift')
            changes[mode] = dict(status='estimate', drift_tol=round(delta,7))
    return dict(q=q,run=run,changes=changes)


def summarize(items):
    shifts = [v['drift_tol'] for v in items if v['status']=='estimate']
    return dict(n=len(items), estimates=len(shifts),
                holds=sum(i['status']=='hold' for i in items),
                rescans=sum(i['status']=='rescan' for i in items),
                above_one_tol=sum(s>1 for s in shifts),
                median_drift_tol=round(median(shifts),7) if shifts else None,
                max_drift_tol=max(shifts,default=None))


def analyze(archive):
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        frames = json.loads(z.read('frames.json'))
        scans = {(r['n'],r['r'],r['frame']):r for r in json.loads(z.read('scans.json'))}
        results = [compare(q,run,read_sequence(z,Path(tmp),frames,scans,q,run))
                   for q in RUNS for run in RUNS[q]]
    return dict(scope='Final analysis given archived views. All images consulted at that step are perturbed. No new scores or navigation tests.',
                limitations='Correlated repeats. Drift from the original estimate cannot establish correctness or distance to truth.',
                archive=Path(archive).name,
                settings=dict(contrast='0.9 and 1.1 about each frame mean',blur_sigma_px=1.,
                              noise_sd_fraction_full_scale=.02,noise_seed=SEED,
                              location_tolerance_um=LOCATION_UM,relative_tolerance=RELATIVE,
                              normalization='Euclidean shift / tolerance for locations. Absolute fractional change from baseline / relative tolerance for sizes.'),
                specimens=len(results), overall=summarize([v for r in results for v in r['changes'].values()]),
                by_task={q:summarize([v for r in results if r['q']==q for v in r['changes'].values()]) for q in RUNS},
                by_mode={m:summarize([r['changes'][m] for r in results]) for m in MODES},
                runs=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(analyze(parser.parse_args().archive),indent=2,ensure_ascii=False,allow_nan=False))
