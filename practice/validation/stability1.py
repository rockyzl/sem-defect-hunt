"""Offline Q1 stress replay. Run from sem-defect-hunt with the private ZIP.

python -B practice/validation/stability1.py ../SEM_particle_48_evidence.zip
"""
import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

if __package__ and '.' in __package__:
    from .. import wide_particle as wide
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import wide_particle as wide


TOLERANCE_UM = 2.
CONDITIONS = ('contrast90', 'contrast110', 'blur1', 'noise2')
SEED = 20261217


def change(a, condition, run, frame):
    if condition == 'native':
        return a
    x = a.astype(np.float32)
    if condition in ('contrast90', 'contrast110'):
        center = x.mean(dtype=np.float64)
        x = center + (x-center) * (0.9 if condition == 'contrast90' else 1.1)
    elif condition == 'blur1':
        x = gaussian_filter(x, sigma=1.)
    elif condition == 'noise2':
        rng = np.random.default_rng([SEED, run, frame])
        x += rng.normal(0, 0.02*65535, size=x.shape)
    else:
        raise ValueError('Unexpected perturbation')
    return np.clip(np.rint(x), 0, 65535).astype(np.uint16)


def read_frames(archive, run):
    frames = []
    for i in range(4):
        stem = f'run{run:02d}/frame{i:02d}'
        if i == 3 and stem+'.json' not in archive.namelist():
            break
        row = json.loads(archive.read(stem+'.json'))
        with Image.open(BytesIO(archive.read(stem+'.png'))) as im:
            a = np.array(im)
        c = row['controls']
        if a.shape != (768, 1024) or a.dtype != np.uint16 or c['mag'] != (100,100,550,900)[i]:
            raise ValueError('Wrong native frame or magnification')
        if i < 2 and not math.isclose(row['actual_stage']['y'], wide.FIELDS[i]['stageY']):
            raise ValueError('Unrecognized survey positions')
        # Original export only retained optics and stage. No alarm field.
        state = dict(controls=c, readouts=dict(mag=c['mag'], touchAlarm=False,
                                              pixel=row['pixel_m'], stage=row['actual_stage']))
        frames.append((a, state))
    return frames


def pick(surveys):
    candidates = []
    for a, state in surveys:
        candidates.extend(wide.isolated(a, state))
    try:
        return wide.choose(candidates)[0], 'selected'
    except ValueError as exc:
        if str(exc) not in ('Ambiguous peaks', 'No strong isolated peak'):
            raise
        return None, 'ambiguous' if str(exc).startswith('Ambiguous') else 'weak'


def refine(views, initial):
    # This is a separate, conditional test. The fixed high-magnification
    # images belong to the original acquisition, not a changed survey.
    for a, state in views:
        try:
            res = wide.check_target(a, state, initial)
        except ValueError as exc:
            if str(exc) == 'Unsupported frame geometry':
                raise
            return None, 'hold'
        if 'stage_um' in res:
            return res['stage_um'], str(state['readouts']['mag'])
    return None, 'extra_view_needed'


def drift(x, y):
    if x is None or y is None:
        return None
    return round(math.dist(x, y)/TOLERANCE_UM, 6)


def replay(frames, run):
    top, _ = pick(frames[:2])
    if top is None:
        raise ValueError(f'Native survey failed for run {run}')
    baseline, mag = refine(frames[2:], top)
    if baseline is None:
        raise ValueError(f'Native refinement failed for run {run}')
    stage = frames[2][1]['readouts']['stage']
    native_move = drift([stage[k]*1e6 for k in 'xy'], top['stage_um'])
    tests = {}
    for condition in CONDITIONS:
        changed = [(change(a, condition, run, i), state) for i,(a,state) in enumerate(frames)]
        cand, status = pick(changed[:2])
        detail, action = refine(changed[2:], top)
        tests[condition] = dict(survey=status,
                                survey_shift=drift(cand['stage_um'] if cand else None, top['stage_um']),
                                fixed_detail=action, detail_shift=drift(detail, baseline),
                                magnification_changed=detail is not None and action != mag)
    return dict(run=run, original_detail_mag=mag, native_move_shift=native_move, tests=tests)


def summarize(trials):
    out = {}
    for key in ('survey','detail'):
        shifts = [r[key+'_shift'] for r in trials if r[key+'_shift'] is not None]
        out[key] = dict(evaluable=len(shifts), withheld=len(trials)-len(shifts),
                        drift_gt_tolerance=sum(d>1 for d in shifts),
                        max_shift_in_tolerances=max(shifts,default=None))
    out['survey_status'] = dict(Counter(t['survey'] for t in trials))
    out['detail_status'] = dict(Counter(t['fixed_detail'] for t in trials))
    out['changed_detail_magnification'] = sum(t['magnification_changed'] for t in trials)
    return out


def benchmark(archive):
    with ZipFile(archive) as z:
        rows = [replay(read_frames(z, r),r) for r in range(19,43)]
    tests = [t for row in rows for t in row['tests'].values()]
    return dict(scope='Q1 R19–42. Only original 16-bit PNG and frame metadata. No answer records.',
                limitations=('Recorded views, not a closed-loop simulation. Survey and detail tested separately. '
                             'Detail conditioned on native survey choice. Archived state lacks alarms, assumed clear. '
                             'Changes measured against algorithm baseline, not truth. Conditions on a shared specimen '
                             'are correlated. No additional official trials or scores.'),
                protocol=('Contrast about per-frame mean at 90% or 110%, Gaussian blur sigma 1 px, or '
                          'independent Gaussian noise SD 2% of full scale, rounded and clipped to uint16. '
                          'All shifts are Euclidean distances divided by 2 micrometres.'),
                seed=SEED, specimens=len(rows), perturbations=len(tests),
                max_native_move_shift=max(r['native_move_shift'] for r in rows),
                by_condition={k:summarize([r['tests'][k] for r in rows]) for k in CONDITIONS},
                combined=summarize(tests), runs=rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    report=benchmark(parser.parse_args().archive)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
