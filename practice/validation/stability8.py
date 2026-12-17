"""Recheck Q8 under deterministic, synthetic imaging changes at fixed views.

Run from the project directory with
python -B practice/validation/stability8.py ../SEM_Validation_Evidence.zip ../SEM_Followup_Evidence.zip
Only native image records and scan settings are read. No stored answers are used.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import ndimage as nd

if __package__:
    from . import quick8
    from .fast import decode
else:
    import quick8
    from fast import decode

# offset and extra Gaussian noise SD in levels out of 256, contrast around
# the actual frame median, blur SD in native pixels. These are stress settings
# and are not fitted to the unknown distribution of future observations.
CASES = {
    'clean': (0, 1., 0., 0.),
    'lighter': (8, 1., 0., 0.),
    'darker': (-8, 1., 0., 0.),
    'contrast': (0, .85, 0., 0.),
    'blur': (0, 1., .7, 0.),
    'noise': (0, 1., 0., 3.),
    'combined': (-4, .92, .5, 2.),
}
GROUPS = ('overview', 'survey', 'detail')
NEEDED = (0, 10, 11, 12, 13)


def perturb(a, case, run, i):
    if case == 'clean':
        return a
    offset, gain, sigma, noise = CASES[case]
    x = a.astype(np.float64)
    if sigma:
        x = nd.gaussian_filter(x, sigma)
    if gain != 1.:
        x = x*gain + (1-gain)*np.median(x)
    x += 256*offset
    if noise:
        x += np.random.default_rng([20261217, run, i]).normal(0, noise*256, a.shape)
    return np.clip(np.rint(x), 0, 65535).astype(np.uint16)


def proposal(group, rows, images):
    """Independent stage, deliberately ignores predictions at other stages."""
    try:
        if group == 'overview':
            return (0,), quick8.overview_bars(images[0])
        n = 12 if group == 'survey' else 14
        out = quick8.plan(None, rows[:n], reader=images.__getitem__)
        if 'hold' in out:
            return None
        if group == 'survey':
            dest = out['scans'][0]
            return (dest['frame'], dest['mag']), [dest['pixel']]
        return (13,), [out['pixel']]
    except ValueError:
        return None


def probe(rows, images):
    """Optional survey-only proposal. Never authorizes a final answer.

    Ask for a new view only when two mildly sharpened residual images suggest
    the exact same site. Both views contain the same noise and can agree on
    an artifact. Confirmation must use a new exposure of the proposed site.
    """
    candidates = []
    for amount in (0.8, 1.6):
        views={}
        for i in (10,11):
            x=images[i].astype(float)
            y=x+amount*(x-nd.gaussian_filter(x,1.0))
            views[i]=np.clip(np.rint(y),0,65535).astype(np.uint16)
        out=proposal('survey',rows,views)
        if out is None:
            return None
        candidates.append(out)
    a,b=candidates
    return a if a==b else None


def assess(base, current, rows):
    if not base:
        return dict(status='baseline_hold')
    if not current:
        return dict(status='hold')
    if current[0][0] != base[0][0]:
        return dict(status='different_view')
    if current[0] != base[0] and current[1] == base[1]:
        return dict(status='same_site_changed_zoom')
    delta=max(math.dist(a,b) for a,b in zip(base[1],current[1],strict=True))
    return dict(status='shift' if delta else 'same', max_shift_px=round(delta,4),
                max_shift_um=round(delta*rows[current[0][0]]['pitch'],6))


def specimens(path):
    with ZipFile(path) as z:
        rows={(r['r'],r['frame']):r for r in json.loads(z.read('scans.json')) if r['n']==8}
        fs={(r['practice_run'],r['frame']):r for r in json.loads(z.read('frames.json')) if r['q']==8}
        for r in sorted({k[0] for k in rows}):
            images={}
            for i in NEEDED:
                f=fs[r,i]
                data=z.read(f['file'])
                if hashlib.sha256(data).hexdigest()!=f['sha256']:
                    raise ValueError('Image digest mismatch')
                images[i]=decode(data)
            yield r,[rows[r,i] for i in range(14)],images


def examine(r, rows, native):
    baseline={g:proposal(g,rows,native) for g in GROUPS}
    result=[]
    for case in CASES:
        images={i:perturb(a,case,r,i) for i,a in native.items()}
        row=dict(run=r,case=case)
        for g in GROUPS:
            current=baseline[g] if case=='clean' else proposal(g,rows,images)
            row[g]=assess(baseline[g],current,rows)
            if g=='survey' and current is None:
                row['probe']=assess(baseline[g],probe(rows,images),rows)
        result.append(row)
    return result


def summarize(rows):
    stats={}
    for g in GROUPS:
        counts=Counter(row[g]['status'] for row in rows)
        shifts=[row[g]['max_shift_um'] for row in rows if 'max_shift_um' in row[g]]
        stats[g]=dict(counts=dict(counts),largest_comparable_um=max(shifts,default=None))
    return stats


def report(paths):
    detail=[row for path in paths for r,rows,ims in specimens(path) for row in examine(r,rows,ims)]
    clean=[d for d in detail if d['case']=='clean']
    if sorted(d['run'] for d in clean)!=list(range(6,12)):
        raise ValueError('Expected Q8 R6 to R11 once each')
    stress=[d for d in detail if d['case']!='clean']
    return dict(scope='Fixed views at three independent stages, not a chained navigation replay. '
                'All shifts are relative to the current clean algorithm. Never ground-truth errors. '
                'Repeated perturbations of the same six specimens do not increase the independent sample count. '
                'R6, R7 and R11 informed development.',
                parameters=['offset_8bit','contrast_at_median','blur_sigma_px','extra_noise_sd_8bit'],
                cases=CASES,n_specimens=len(clean),n_perturbed_per_stage=len(stress),
                baseline=summarize(clean),stress=summarize(stress),
                optional_probe=dict(scope='Retrospective on holds only. Two unsharp settings must give identical proposals. '
                    'Propose a new image, never submit or count as correct. No fresh exposure was made.',
                    counts=dict(Counter(row['probe']['status'] for row in stress if 'probe' in row))),
                detail=detail)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs=2,type=Path)
    print(json.dumps(report(parser.parse_args().paths),indent=2,allow_nan=False))
