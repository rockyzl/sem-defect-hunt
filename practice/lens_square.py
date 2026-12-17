"""Offline Q6/Q7 BSE survey and axis-aligned square measurement.

Run with Q, the raw 100x PNG and optionally a closer PNG of the same sample.
Each needs the same-stem scan summary JSON. Use native, freshly refreshed,
unrotated images. The survey proposes a closer view in SI control units.
At 100x, use BSE 15 kV, spot 8, 3 us dwell and WD/focus 30 mm. The zoom
dictionary changes only stage, detector, magnification, voltage and spot.
Review material identity and sharpness visually before using any result.
The internal checks measure consistency, not error against hidden truth.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _number(x):
    if type(x) not in (int, float) or not -math.inf < x < math.inf:
        raise ValueError('Expected finite scan values')
    return x


def _frame(image, state):
    a = np.asarray(image)
    if (a.shape != (768, 1024) or a.dtype != np.uint16
            or not np.all(np.any(a, axis=1))):
        raise ValueError('Expected complete 1024x768 uint16 scan')
    try:
        c, r = state['controls'], state['readouts']
        stage = r['stage']
        mag, pixel = _number(r['mag']), _number(r['pixel'])
        origin = [_number(stage[key]) for key in ('x', 'y')]
        settings = [_number(c[key]) for key in ('stageX', 'stageY')]
        if (c['detector'] != 'bse' or c['res'] != '1024x768'
                or not 100 <= mag <= 500000 or mag != c['mag']
                or not 0 < pixel < 1e-5 or not math.isclose(pixel, .127/(mag*1024), rel_tol=.002)
                or any(abs(x) > .0006 for x in origin + settings)
                or math.dist(origin, settings) > 1e-10
                or any(abs(_number(c[k])) > 1e-10 for k in ('tilt','rot','srot','bsX','bsY'))
                or any(abs(_number(stage[k])) > 1e-10 for k in ('tilt','rot'))
                or r['beam'] is not True or r['touchAlarm'] is not False
                or r['charging'] is not False or r['scan']['frozen'] is not False):
            raise ValueError('Unsupported geometry or scan state')
    except (KeyError, TypeError) as exc:
        raise ValueError('Incomplete scan state') from exc
    return a.astype(float), mag, pixel * 1e6, np.array(origin) * 1e6


def _lens(a):
    # The peripheral test array can itself be a strong square. Confine
    # detection to the largest filled, approximately circular bright region.
    smooth = ndi.gaussian_filter(a, 3.5)
    background, bright = np.percentile(smooth, (50, 95))
    labels, count = ndi.label(smooth > (background + bright) / 2)
    if not count:
        return None
    biggest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    mask = ndi.binary_fill_holes(labels == biggest)
    y, x = np.nonzero(mask)
    w, h = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    if (min(w,h) < 120 or max(w,h) > 1.15 * min(w,h)
            or not .70 < len(x)/(w*h) < .86
            or min(x.min(), y.min(), 1023-x.max(), 767-y.max()) < 2):
        return None
    return ndi.binary_erosion(mask, iterations=5)


def _edges(a, center, side, sigma, split=False):
    """Signed derivative peaks across each edge, averaging away from corners."""
    out = []
    for plane, (u, v) in ((a, center), (a.T, center[::-1])):
        profiles = []
        bands = [(-.33, .33)]
        if split:
            bands.extend([(-.33, 0), (0, .33)])
        for lo, hi in bands:
            profile = plane[round(v + lo*side):round(v + hi*side)].mean(axis=0)
            d = ndi.gaussian_filter1d(profile, sigma, order=1)
            noise = max(1e-9, 1.4826 * np.median(np.abs(d)))
            left, stop, start, right = [round(u + k*side) for k in (-.72,-.28,.28,.72)]
            i = left + int(np.argmax(d[left:stop]))
            j = start + int(np.argmin(d[start:right]))
            profiles.append((i + .5, j + .5, float(min(d[i], -d[j])/noise)))
        out.append(profiles)
    edges = np.array(out)
    return edges[:,0,:2].mean(axis=1), edges[:,0,1]-edges[:,0,0], edges


def survey(image, state, q):
    """Find one dark (Q6) or bright (Q7) patch inside the metalens at 100x."""
    a, mag, pitch, origin = _frame(image, state)
    if type(q) is not int or q not in (6, 7) or mag != 100:
        raise ValueError('Use Q6 or Q7 and a 100x BSE overview')
    result = dict(q=q, status='inspect_again', reason='no_complete_lens')
    lens = _lens(a)
    if lens is None:
        return result
    signed = a if q == 7 else -a
    smooth = ndi.gaussian_filter(signed, 1.7)
    center = np.median(smooth[lens])
    noise = max(1., 1.4826*np.median(np.abs(smooth[lens]-center)))
    labels, _ = ndi.label(lens & (smooth-center > 4.5*noise))
    candidates = []
    for idx, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        w, h = xs.stop-xs.start, ys.stop-ys.start
        if (min(w,h) < 7 or max(w,h) > 60 or max(w,h) > 1.3*min(w,h)
                or np.mean(labels[ys,xs] == idx) < .72):
            continue
        guess = np.array([xs.start+w/2, ys.start+h/2])
        if np.any(np.minimum(guess, [1024,768]-guess) < .75*max(w,h)):
            continue
        xy, widths, edges = _edges(signed, guess, (w+h)/2, 1.)
        if (min(widths) < 6 or max(widths) > 1.25*min(widths)
                or edges[:,0,2].min() < 3):
            continue
        candidates.append((xy, widths))
    if len(candidates) != 1:
        result.update(reason='ambiguous' if candidates else 'no_square',
                      candidates=len(candidates))
        return result
    xy, widths = candidates[0]
    stage = origin + ([512,384] - xy) * pitch
    if max(abs(stage)) > 600:
        return dict(q=q, status='inspect_again', reason='stage_range')
    # Keep the predicted span below 450 px so the edge bands fit vertically.
    zoom_mag = min(650 if q == 6 else 2300, int(450 * mag / max(widths)))
    zoom = dict(stageX=float(stage[0]*1e-6), stageY=float(stage[1]*1e-6),
                mag=zoom_mag, detector='bse', hv=8000 if q == 6 else 10000,
                spot=4 if q == 6 else 5)
    return dict(q=q, status='zoom', image_xy=xy.tolist(), axes_px=widths.tolist(),
                stage_um=stage.tolist(), side_um=float(widths.mean()*pitch), zoom=zoom)


def measure(image, state, overview):
    """Re-find all four edges at higher magnification using the survey prediction."""
    a, mag, pitch, origin = _frame(image, state)
    if (mag <= 100 or not isinstance(overview, dict) or overview.get('status') != 'zoom'
            or overview.get('q') not in (6, 7)):
        raise ValueError('Expected a successful survey and a closer scan')
    q = overview['q']
    stage = overview.get('stage_um')
    if (not isinstance(stage, list) or len(stage) != 2
            or any(abs(_number(v)) > 600 for v in stage)):
        raise ValueError('Invalid predicted position')
    side = _number(overview.get('side_um'))
    if not 0 < side < 100:
        raise ValueError('Invalid predicted size')
    side /= pitch
    guess = [512,384] + (origin - stage)/pitch
    if side < 40 or np.any(np.minimum(guess, [1024,768]-guess) < .75*side):
        return dict(q=q, status='inspect_again', reason='scale_or_clipping')
    xy, widths, edges = _edges(a if q == 7 else -a, guess, side, 2., split=True)
    stage = origin + ([512,384] - xy)*pitch
    shift = float(np.max(np.abs(edges[:,1,:2] - edges[:,2,:2])))
    deviation = float(np.ptp(widths)/widths.mean())
    weakest = float(edges[:,0,2].min())
    delta = math.dist(stage, overview['stage_um'])
    checks = dict(
        four_edges=weakest >= 2.6,
        stable_edges=shift <= max(3, .02*widths.mean()),
        square=deviation <= (.06 if q == 6 else .02),
        scale=bool(np.max(np.abs(widths/side - 1)) <= .25),
        center=delta <= 3 and max(abs(stage)) <= 600)
    result = dict(status='inspect_again', q=q, checks={k:bool(v) for k,v in checks.items()},
                  axes_px=widths.tolist(), edge_shift_px=shift, axis_mismatch=deviation,
                  weakest_edge_mad=weakest, center_delta_um=delta)
    if all(checks.values()):
        result.update(status='review', stage_um=stage.tolist(), image_xy=xy.tolist(),
                      side_um=float(widths.mean()*pitch))
    return result


def _load(path):
    with Image.open(path) as image:
        return np.asarray(image), json.loads(path.with_suffix('.json').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('q', type=int, choices=(6,7))
    parser.add_argument('overview', type=Path)
    parser.add_argument('detail', type=Path, nargs='?')
    args = parser.parse_args()
    result = survey(*_load(args.overview), args.q)
    if args.detail and result['status'] == 'zoom':
        result = measure(*_load(args.detail), result)
    print(json.dumps(result, indent=2, allow_nan=False))
