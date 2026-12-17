"""Q9 radiometric cross-check. From sem-defect-hunt, run
python -B practice/validation/profile9.py local/series/all/q9r17
python -B practice/validation/profile9.py --audit local/series/all

The integrated signal is less sensitive to a blurred edge than a peak position.
Brightness, saturation, specimen geometry and halo formation still bias it.
A nominal width is estimated from historic accepted *proxies* at the
prescribed settings. A disagreement calls for an independent view. Never
submit this advisory or use it to resolve an ambiguous narrow band alone.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

if __package__:
    from . import read9, blind_audit
else:
    import read9, blind_audit

# Rounded Theil-Sen slope and median residual, developed on R8–21.
FIT = (.0112, -10.)
SETTINGS = {'inlens': (14, -8), 'etd': (22, -4)}


def integrate(a, pitch):
    if a.shape != (768, 1024) or a.dtype != np.uint16 or not .5 < pitch < 1.2:
        raise ValueError('Expected one native Q9 high-magnification scan')
    a = a.astype(float)
    b = gaussian_filter(a, 2.)
    lo, hi = np.percentile(b, (10, 95))
    centers = list(read9.taper._tops(b, lo+.4*(hi-lo)))
    if len(centers) != 1:
        return None
    y, x, radius = centers[0]
    limit = int(min(y, x, 768-y, 1024-x))
    if (limit-radius)*pitch < 55:
        return None
    rows = read9.taper._profiles(a, y, x, limit)
    curve = gaussian_filter1d(np.median(rows, axis=0), 2.4/pitch)/257
    rise = np.argmax(np.gradient(curve)[:int(1.3*radius)])
    bg = np.median(curve[:int(.65*rise)]) if rise > 10 else 0.
    profile = curve-bg
    amp = profile.max()
    if not (.7*radius < rise < 1.4*radius and 30 < amp < 150 and 62 < bg < 84):
        return None
    # Integrate signed excess between low relative-contrast thresholds.
    start = int(np.argmax(profile > .10*amp))
    stop = len(profile)-int(np.argmax(profile[::-1] > .12*amp))
    if start < 6 or stop+5 >= limit or (stop-start)*pitch > 200:
        return None
    return float(profile[start-6:stop].sum()*pitch)


def estimate(areas, fit=FIT):
    # One pooled observation per pillar, irrespective of the number of views.
    n = len(areas)
    out = dict(pairs=n, submit=False, estimate_rad=None, review='need matched pairs')
    if n < 2:
        return out
    mass = median(areas)
    if not 3500 < mass < 16200:
        return dict(out, review='outside historical range')
    spread = max(abs(v/mass-1) for v in areas)
    width = fit[0]*mass+fit[1]
    if width <= 0 or spread > .17:
        return dict(out, review='inconsistent integrated signal')
    value = round(math.atan(width/600), 6)
    why = 'narrow or halo, independent view required' if mass < 6200 else 'cross-check only'
    return dict(out, review=why, estimate_rad=value, signal=round(mass, 3),
                max_relative_spread=round(spread, 4))


def measure(folder):
    seen, views = set(), {}
    folder = folder.resolve()
    with (folder/'trace.jsonl').open() as f:
        for line in f:
            if '"proposal"' in line:
                break
            if '"image"' not in line:
                continue
            row = json.loads(line)
            if row['mag'] < 100000 or row['det'] not in SETTINGS:
                continue
            path = (folder/row['image']).resolve()
            meta = path.with_suffix('.json')
            if path.parent != folder or path.suffix != '.png' or meta.is_symlink():
                raise ValueError('Unexpected image path')
            state = json.loads(meta.read_text())
            c, rr = state['controls'], state['readouts']
            det = c['detector']
            if (rr['scan']['frame'] in seen or rr['charging'] or rr['touchAlarm']
                    or not rr['beam'] or rr['scan']['frozen'] or det != row['det']
                    or (c['contrast'], c['brightness']) != SETTINGS[det]
                    or (c['hv'],c['spot'],c['dwell']) != (1500,1,1.2e-6)
                    or any(c[k] for k in ('tilt','rot','srot','bsX','bsY'))):
                continue
            seen.add(rr['scan']['frame'])
            site = c['stageX'], c['stageY']
            # Use only the initial top-down acquisition at each site.
            if det in views.setdefault(site, {}):
                continue
            with Image.open(path) as im:
                mass = integrate(np.asarray(im), rr['pixel']*1e9)
            optics = tuple(c[k] for k in ('mag','focus','stigX','stigY'))
            views[site][det] = optics, mass
    sites, masses = [], []
    for site, pair in views.items():
        if set(pair) != set(SETTINGS):
            continue
        (a, ia), (b, ib) = pair.values()
        if a != b or ia is None or ib is None:
            continue
        if any(math.dist(site, prev)<2.5e-7 for prev in sites):
            continue
        sites.append(site)
        masses.append(ia+ib)
    return masses


def calibrate(xy):
    slope = median((v-y)/(u-x) for (x,y),(u,v) in combinations(xy, 2) if x != u)
    return slope, median(y-slope*x for x,y in xy)


def audit(root):
    # Development set is explicitly restricted. Proposals are read separately
    # after the image features and cannot change the integrated signal.
    areas = {r:measure(root/f'q9r{r}') for r in range(8,22)}
    feedback, anchors = {}, {}
    for r in areas:
        rows = list(map(json.loads,(root/f'q9r{r}'/'trace.jsonl').read_text().splitlines()))
        feedback[r] = [dict(answer_SI=x['SI'], accepted=y['correct'], feedback=y['reason'])
                       for x,y in zip(rows,rows[1:]) if 'proposal' in x]
        for item in feedback[r]:
            if item['accepted'] and len(areas[r])>=2:
                anchors[r] = median(areas[r]), 600*math.tan(item['answer_SI']['value'])
    rows = []
    for r, masses in areas.items():
        fit = calibrate([v for k,v in anchors.items() if k!=r])
        loo, frozen = estimate(masses, fit), estimate(masses)
        imp = lambda item: blind_audit.classify(item['estimate_rad'],feedback[r])[0]
        rows.append(dict(run=r,pairs=len(masses),review=frozen['review'],
                         leave_one_out=imp(loo),fixed_fit=imp(frozen)))
    return dict(scope='Development only. R8-21. Binary verdicts constrain possible targets. '
                      'An ambiguous result is not an accepted answer. A narrow band needs an independent view. '
                      'Leave-one-out excludes only the held-out proxy from fitting. Signal design uses this set.',
                runs=rows, fitted_on_accepted_proxies=len(anchors),
                unrounded_fit=calibrate(list(anchors.values())), fixed_coefficients=FIT,
                summary={k:Counter(row[k] for row in rows) for k in ('leave_one_out','fixed_fit')})


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--audit',action='store_true')
    args = ap.parse_args()
    data = audit(args.directory) if args.audit else estimate(measure(args.directory))
    print(json.dumps(data,indent=2,allow_nan=False))
