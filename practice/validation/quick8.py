"""Offline Q8 planner after the common overview and corner calibration (f0–9).

Usage: python -B quick8.py R. Only reads the requested run's frame events
and images. No instrument, network, submission or file writes.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from corner_optics import estimate_stig
from strip_particle import rank


def overview_bars(a):
    # Preserve the short-bar detector. A larger die can exceed its height
    # cutoff. Use two distinct thresholds to confirm a tall pair before
    # requesting survey views. This alone can never authorize an answer.
    tall = []
    smooth = nd.gaussian_filter(a.astype(float), 1.2)
    for p in (97, 98, 96, 95, 99, 94):
        mask = smooth > np.percentile(smooth, p)
        bars, long_bars = [], []
        for sy, sx in nd.find_objects(nd.label(mask)[0]):
            h, w = sy.stop - sy.start, sx.stop - sx.start
            if 70 < h < 180 and 4 < w < 32:
                bars.append(((sx.start+sx.stop)//2, (sy.start+sy.stop)//2, h))
            elif 180 <= h < 220 and 6 < w < 28 and h/w > 7:
                long_bars.append(((sx.start+sx.stop)//2, (sy.start+sy.stop)//2, h))
        if not bars and len(long_bars)==2:
            (x,y,h),(u,v,j) = sorted(long_bars)
            if abs(y-v)<=6 and abs(h-j)<=10 and 205<u-x<465:
                tall.append((x,y,u,v))
        if len(bars) != 2:
            continue
        (x0, y0, h0), (x1, y1, h1) = sorted(bars)
        if abs(y1-y0) <= 6 and abs(h1-h0) <= 10 and 205 < x1-x0 < 465:
            return [[x0+55, y0], [x1-55, y1]]
    if len(tall)>=2 and np.ptp(tall,axis=0).max()<=3:
        x,y,u,v=tall[0]
        return [[x+55,y],[u-55,v]]
    raise ValueError('Check f0. The survey did not identify two aligned comb bars of equal height.')


def tiny(a):
    """A one-row speck may not meet the two-row footprint requirement.
    Propose zoom only. Determine support from repeated teeth in this image.
    """
    z = a.astype(float) / (256 if a.dtype.itemsize == 2 else 1)
    # A narrow comb can occupy less than half the original crop. Find
    # columns that alternate repeatedly before estimating row intensity.
    v=nd.gaussian_filter1d(z,1,axis=0)
    a0,a1=np.percentile(v,[10,90],axis=0)
    signal=v>(a0+a1)/2
    columns=((a1-a0)>32)&(np.count_nonzero(signal[:-1]!=signal[1:],axis=0)>=22)
    columns[:240]=False
    columns[780:]=False
    if columns.sum()<100:
        return []
    profile = np.median(z[:,columns],axis=1)
    lo,hi=np.percentile(profile,[10,90])
    if hi-lo<20:
        return []
    dark=profile < (lo+hi)/2
    # Require a repeated tooth pattern above and below the candidate.
    supported=(np.median(z[~dark],axis=0)-np.median(z[dark],axis=0))>.78*(hi-lo)
    supported=nd.binary_erosion(supported,iterations=4)
    mask=nd.binary_erosion(dark,iterations=1)
    mask[:np.argmax(~dark)]=False
    mask[len(mask)-np.argmax((~dark)[::-1]):]=False
    diff=z-profile[:,None]
    peak=nd.gaussian_filter(diff,.8)
    valid=mask[:,None] & supported[None,:] & (peak==nd.maximum_filter(peak,5))
    y,x=np.where(valid & (peak>22))
    return [(float(peak[j,i]), [int(i), int(j)]) for j,i in zip(y,x)
            if np.sum(diff[j-1:j+2,i-1:i+2]>38)>=2]


def disk(a):
    # Remove the horizontal texture, then measure the filled rim rather
    # than the brightest point on the circumference.
    b = a.astype(float) / (256 if a.dtype.itemsize == 2 else 1)
    profile = np.median(b, axis=1)
    roi = nd.gaussian_filter(b[290:478, 418:606]-profile[290:478, None], 2.)
    labels, _ = nd.label(nd.binary_fill_holes(roi > max(35., .35*roi.max())))
    hits = []
    for key, (sy, sx) in enumerate(nd.find_objects(labels), 1):
        h, w = sy.stop-sy.start, sx.stop-sx.start
        if min(w, h) < 7 or max(w, h) > min(110, 1.6*min(w, h)):
            continue
        mask = labels[sy, sx] == key
        if mask.mean() < .52:
            continue
        dy, dx = nd.center_of_mass(mask)
        hits.append((418+sx.start+dx, 290+sy.start+dy, 290+sy.start, 290+sy.stop))
    if len(hits) != 1:
        raise ValueError('The zoomed image lacks a unique compact particle at the center. Inspect it manually.')
    x, y, top, bottom = hits[0]
    edges = find_peaks(nd.gaussian_filter1d(profile, 1.5), height=110,
                       distance=12, prominence=24)[0]
    above, below = edges[edges < y], edges[edges > y]
    if (not len(above) or not len(below) or top-above[-1] < 3 or
            below[0]-bottom < 3 or profile[round(y)] >= np.percentile(profile, 75)):
        raise ValueError('Check the zoomed image for dark gaps between the particle and both adjacent fingers.')
    return np.array([x, y])


def plan(directory, frames, *, reader=None, map_fn=map):
    n = len(frames)
    if n < 10:
        return {'hold': 'Run the standard survey and corner calibration for f0–9 first.'}
    if n > 14 or [t['frame'] for t in frames] != list(range(n)):
        return {'hold': 'The frame sequence differs from the standard workflow. Verify the current view.'}

    def image(i):
        if reader is not None:
            return reader(i)
        name = frames[i]['image']
        if Path(name).name != name or not name.endswith('.png'):
            raise ValueError('Expected a PNG from the current batch.')
        with Image.open(directory / name) as f:
            a = np.array(f)
        if a.shape != (768, 1024):
            raise ValueError('Expected an original 1024 × 768 frame.')
        return a

    if n < 12:
        if frames[0]['mag'] != 100 or any(t['mag'] != 6100 for t in frames[5:10]):
            return {'hold': 'Calibration magnification differs from the standard sequence.'}
        targets = overview_bars(image(0))
        stig = estimate_stig([image(i) for i in range(5, 10)])
        stig.pop('rescaled')
        if n == 11:
            if frames[10]['mag'] != 562 or frames[10]['cmd'].get('pixel') != targets[0]:
                return {'hold': 'Confirm which section of the comb has been scanned.'}
        scans = [dict(focus_mm=frames[9]['focus'], frame=0, pixel=pos, mag=562,
                      spot=4, detector='bse', contrast=50, brightness=0, dwell_us=3,
                      hv=5700, **stig) for pos in targets[n-10:]]
        return dict(scans=scans, reason='Move 55 px inward from each vertical bar in the survey to cover both sets of interleaved fingers.')

    if any(t['mag'] != 562 or t['det'] != 'bse' for t in frames[10:12]):
        return {'hold': 'Check the two 562× BSE comb views.'}
    if n == 12:
        hits = []
        def rank_view(i):
            return rank(image(i), 'comb', bounds_px=(245, 0, 780, 768), n=2)
        for i, report in enumerate(map_fn(rank_view, (10, 11)), 10):
            if report['gaps'] < 2:
                return {'hold': f'Frame f{i} did not resolve a gap between fingers.'}
            hits.extend((c['robust_z'], i, c['image_xy']) for c in report['candidates'])
        hits.sort(reverse=True)
        if not hits or hits[0][0]<6:
            weak=sorted([(score,idx,xy) for idx, spots in enumerate(
                         map_fn(lambda k: tiny(image(k)), (10,11)), 10)
                         for score,xy in spots],reverse=True)
            if len(weak)==1:
                score,idx,xy=weak[0]
                scan=dict(detector='etd',spot=1,dwell_us=2,brightness=-6,contrast=34,
                          frame=idx,pixel=xy,mag=8900,hv=2000)
                return dict(scans=[scan,dict(mag=12500)],
                            reason='Check the faint signal in a single row at two high magnifications before deciding.')
        if not hits or hits[0][0] < 6 or (len(hits)>1 and hits[1][0] >= min(6., .8*hits[0][0])):
            return {'hold': f'No unique strong candidate in the gaps. Inspect f10 and f11. Candidates {hits[:3]}'}
        score, i, pos = hits[0]
        optics = {k: frames[11]['cmd'][k] for k in ('stigX', 'stigY')}
        scan = dict(focus_mm=frames[11]['focus'], detector='etd', spot=1,
                    dwell_us=2, brightness=-6, contrast=34, frame=i, pixel=pos,
                    mag=5650, hv=2000, **optics)
        return dict(scans=[scan, {'mag': 6950}],
                    reason=f'The only strong candidate in a gap in f{i} is {pos}, z={score}. Check isolation and center with ETD at two magnifications.')

    mags=(8900,12500) if frames[12]['mag']==8900 else (5650,6950)
    if any(t['mag'] != m or t['det'] != 'etd' for t, m in zip(frames[12:], mags)):
        return {'hold': 'The zoom settings have changed. Inspect the image manually.'}
    if n == 13:
        return dict(scans=[{'mag':mags[1]}],reason='Increase magnification at the same position to check the center.')

    centers = list(map_fn(lambda i: disk(image(i)), (12, 13)))
    stage = [np.array(t['xy']) + (np.array([512, 384])-p)*t['pitch']
             for t, p in zip(frames[12:], centers)]
    delta = np.linalg.norm(stage[1]-stage[0])
    if delta > .08:
        return {'hold': f'The two center estimates differ by {delta:.3f} µm. Inspect them manually.'}
    return dict(pixel=np.rint(centers[1]).astype(int).tolist(),
                reason=f'Both magnifications show a particle separate from the fingers. Centers differ by {delta:.3f} µm. Use the centroid in f13.')


def main():
    directory = HERE / f'q8r{int(sys.argv[1])}'
    trace = directory / 'trace.jsonl'
    frames = []
    if trace.exists():
        with trace.open() as f:
            for line in f:
                if '"frame"' in line and '"cmd"' in line and '"image"' in line:
                    row = json.loads(line)
                    if 'frame' in row:
                        frames.append(row)
    return plan(directory, frames)


if __name__ == '__main__':
    try:
        print(json.dumps(main(), ensure_ascii=False, allow_nan=False))
    except (IndexError, KeyError, TypeError, OSError, ValueError) as exc:
        print(json.dumps({'hold': str(exc)}, ensure_ascii=False))
