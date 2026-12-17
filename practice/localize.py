"""Rank BSE candidates at 100x, then refine a centered 550x scan. No network."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SURVEY = dict(stageX=0, stageY=0, tilt=0, rot=0, srot=0, wd=.03, focus=.03,
              bsX=0, bsY=0, stigX=0, stigY=0, mag=100, spot=8, hv=15000,
              dwell=3e-6, detector='bse', brightness=-5, contrast=40, res='1024x768')


def zoom(x_um, y_um):
    if not all(abs(v) <= 600 for v in (x_um, y_um)):
        raise ValueError('Outside stage range')
    return dict(mag=550, stageX=x_um*1e-6, stageY=y_um*1e-6, wd=.03, focus=.03,
                spot=4, dwell=8e-6, brightness=-6, contrast=37)


def locate(r, u, v):
    # Observed axis convention after zeroing all rotations and beam shifts.
    pitch = r['pixel'] * 1e6
    x = r['stage']['x'] * 1e6 + (512 - u) * pitch
    y = r['stage']['y'] * 1e6 + (384 - v) * pitch
    return [round(float(x), 3), round(float(y), 3)]


def candidates(a, r):
    b = ndi.gaussian_filter(a.astype(float), .85)
    residual = b - ndi.gaussian_filter(a.astype(float), 4.5)
    peaks = np.argwhere((residual == ndi.maximum_filter(residual, size=9)) & (residual > 0))
    out = []
    for y, x in sorted(peaks, key=lambda p: residual[tuple(p)], reverse=True)[:250]:
        if x < 8 or y < 8 or x >= 1016 or y >= 760:
            continue
        patch = b[y-7:y+8, x-7:x+8]
        med = np.median(patch)
        lab, _ = ndi.label(patch > med + .39*(patch[7, 7]-med))
        if not lab[7, 7]:
            continue
        ys, xs = np.where(lab == lab[7, 7])
        w, h = int(np.ptp(xs)+1), int(np.ptp(ys)+1)
        if min(w, h) < 3 or max(w, h) > 10:
            continue
        u, v = x+xs.mean()-6.5, y+ys.mean()-6.5
        score = residual[y, x]*min(w, h)/max(w, h)*min(1., len(xs)/13)
        xy = locate(r, u, v)
        if max(map(abs, xy)) <= 600:
            out.append(dict(rank_score=int(score), image_xy=[round(float(u), 2), round(float(v), 2)],
                            size_px=[w, h], stage_um=xy))
    return sorted(out, key=lambda o: o['rank_score'], reverse=True)


def refine(a, r):
    """Independent centroids, using 25% and 50% of the local signal range."""
    c = ndi.gaussian_filter(a.astype(float), 1.25)[300:468, 428:596]
    med = np.median(c)
    delta = c.max() - med
    if delta < 7 * max(1, np.median(np.abs(c-med))):
        raise ValueError('Insufficient contrast')
    levels = []
    for t in (.25, .5):
        lab, nn = ndi.label(c > med + t*delta)
        if not nn:
            raise ValueError('No central component')
        k = np.argmax(np.bincount(lab.ravel())[1:])+1
        y, x = np.where(lab == k)
        u, v = x.mean()+428.5, y.mean()+300.5
        w, h = int(np.ptp(x)+1), int(np.ptp(y)+1)
        if (min(w, h) < .68*max(w, h) or np.hypot(u-512, v-384) > 22 or
                max(w, h) > 115 or len(x) < .50*w*h):
            raise ValueError('Uncertain component geometry')
        levels.append(dict(size_px=[w, h], stage_um=locate(r, u, v)))
    if np.linalg.norm(np.subtract(levels[0]['stage_um'], levels[1]['stage_um'])) > .6:
        raise ValueError('Inconsistent centroids')
    return levels


def analyze(a, state):
    r, controls = state['readouts'], state['controls']
    if (a.shape != (768, 1024) or a.dtype != np.uint16 or r['touchAlarm'] or
            controls['detector'] != 'bse' or controls['res'] != '1024x768' or
            any(abs(controls[k]) > 1e-10 for k in ('rot','tilt','srot','bsX','bsY')) or
            abs(r['stage']['tilt']) > 1e-10 or abs(r['stage']['rot']) > 1e-10 or
            not np.isclose(r['pixel']*1024, .127/r['mag'], rtol=.002, atol=1e-10)):
        raise ValueError('Unsupported frame geometry')
    if r['mag'] == 100:
        choices = candidates(a, r)
        if not choices or (len(choices)>1 and choices[0]['rank_score'] < 1.35*choices[1]['rank_score']):
            raise ValueError('No unique candidate')
        return dict(choices=choices[:3], move=zoom(*choices[0]['stage_um']))
    if r['mag'] not in (550, 900):
        raise ValueError('Use 100x, 550x or 900x')
    levels = refine(a, r)
    if min(levels[1]['size_px']) < 25:
        if r['mag'] == 550:
            return dict(levels=levels, move=dict(mag=900, spot=3, dwell=9e-6))
        raise ValueError('Too small at 900x')
    return dict(levels=levels, stage_um=levels[1]['stage_um'])


def from_file(png):
    with Image.open(png) as img:
        return analyze(np.asarray(img), json.loads(png.with_suffix('.json').read_text()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('png', type=Path)
    print(json.dumps(from_file(parser.parse_args().png), indent=2))
