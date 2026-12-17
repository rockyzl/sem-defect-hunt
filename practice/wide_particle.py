"""Two overlapping surveys for SEM particle practice. Never sends requests."""
import math

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .localize import SURVEY, locate, zoom, analyze
else:
    from localize import SURVEY, locate, zoom, analyze

# At 100x each Y half-width is 476.25 um. Both fields span ±676.25 um together.
FIELDS = [dict(SURVEY, stageY=y) for y in (-200e-6, 200e-6)]


def isolated(a, state):
    r, c = state['readouts'], state['controls']
    if (a.dtype != np.uint16 or a.shape != (768, 1024) or r['mag'] != 100
            or r['touchAlarm'] or c['detector'] != 'bse' or c['res'] != '1024x768'
            or not np.isclose(r['pixel']*1024, .00127, rtol=.002, atol=1e-10)
            or any(abs(c[k])>1e-10 for k in ('tilt','rot','srot','bsX','bsY'))
            or abs(r['stage']['tilt'])>1e-10 or abs(r['stage']['rot'])>1e-10):
        raise ValueError('Unexpected geometry')
    b = ndi.gaussian_filter(a.astype(float), .85)
    residual = b - ndi.gaussian_filter(a.astype(float), 5)
    peaks = np.argwhere((residual == ndi.maximum_filter(residual, size=9)) & (residual > 2500))
    ext = np.pad(b, 12, mode="edge")
    out = []
    for y, x in sorted(peaks, key=lambda p: residual[tuple(p)], reverse=True)[:450]:
        if x < 5 or y < 5 or x >= 1019 or y >= 763:
            continue
        patch = ext[y:y+25, x:x+25]
        med = np.median(patch)
        delta = patch[12, 12] - med
        if delta < 4000:
            continue
        lab, _ = ndi.label(patch > med+.4*delta)
        if not lab[12,12]:
            continue
        yy, xx = np.where(lab == lab[12,12])
        w, h = int(np.ptp(xx)+1), int(np.ptp(yy)+1)
        if (max(w,h)>13 or min(w,h)<3 or xx.min()==0 or yy.min()==0
                or xx.max()==24 or yy.max()==24):
            continue
        u, v = float(x+xx.mean()-11.5), float(y+yy.mean()-11.5)
        xy = locate(r, u, v)
        if max(map(abs,xy)) > 600:
            continue
        score = delta*min(1, len(yy)/15)*min(w,h)/max(w,h)
        out.append(dict(rank_score=int(score), stage_um=xy, image_xy=[round(u,2),round(v,2)],
                        size_px=[w,h]))
    return sorted(out, key=lambda o: o['rank_score'], reverse=True)


def choose(choices):
    ordered = []
    for item in sorted(choices, key=lambda o: o['rank_score'], reverse=True):
        if all(math.dist(item['stage_um'], x['stage_um']) > 4 for x in ordered):
            ordered.append(item)
    if not ordered or ordered[0]['rank_score'] < 16000:
        raise ValueError('No strong isolated peak')
    if len(ordered)>1 and ordered[0]['rank_score'] < 1.25*ordered[1]['rank_score']:
        raise ValueError('Ambiguous peaks')
    return ordered[:3]


def check_target(a, state, initial):
    result = analyze(a, state)
    xy = result['levels'][1]['stage_um']
    if math.dist(xy,initial['stage_um'])>1.8:
        raise ValueError('Inconsistent image locations')
    return result
