"""Offline Q2 BSE edge sensitivity. No output authorizes a submission.

Use a fresh, level, calibrated uint16 BSE detail of an isolated bright disk.
The caller checks scan state and sample identity. Pass the separate ETD
charging readout only for follow-up planning. ETD pixels are never measured.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from . import particle_size
else:
    import particle_size


LEVELS = (.4, .5, .6)
AXES = 72
LIMIT = .04


def _chords(image, pitch):
    """Independent center and paired edge crossings, without the radial fit."""
    a = ndi.gaussian_filter(image.astype(float), 1.5)
    bg, peak = np.percentile(a, (50, 99.5))
    noise = max(1., 1.4826*np.median(abs(a-bg)))
    if peak-bg < 6*noise:
        raise ValueError('weak_contrast')
    labels, n = ndi.label(a > (bg+peak)/2)
    if not n:
        raise ValueError('missing_disk')
    areas = np.bincount(labels.ravel())[1:]
    if np.count_nonzero(areas >= .5*areas.max()) != 1:
        raise ValueError('multiple_disks')
    mask = ndi.binary_fill_holes(labels == 1+areas.argmax())
    y, x = ndi.center_of_mass(mask)
    radius = math.sqrt(mask.sum()/math.pi)
    h, w = a.shape
    if radius < 20 or min(x, y, w-1-x, h-1-y) < 1.45*radius:
        raise ValueError('size_or_clipping')
    # Average within disjoint angular sectors to suppress interior grain.
    samples = 9
    theta = ((np.arange(2*AXES*samples)[:,None]-samples//2)
             * math.pi/(AXES*samples))
    r = np.arange(.35*radius, 1.45*radius, .5)
    profiles = ndi.map_coordinates(a, [y+r*np.sin(theta), x+r*np.cos(theta)], order=1)
    profiles = profiles.reshape(2*AXES,samples,-1).mean(axis=1)
    inner = np.median(profiles[:,r < .65*radius], axis=1)
    outer = np.median(profiles[:,r > 1.25*radius], axis=1)
    contrast = inner-outer
    usable = contrast >= 5*noise
    unique = usable.copy()
    widths = []
    for level in LEVELS:
        d = profiles - (outer+level*contrast)[:,None]
        crossing = (d[:,:-1]>=0) & (d[:,1:]<0)
        # The physical exterior is approached from the background. Preserve
        # the number of strictly unique crossings as a separate diagnostic.
        unique &= crossing.sum(axis=1)==1
        usable &= crossing.any(axis=1)
        k = crossing.shape[1]-1-crossing[:,::-1].argmax(axis=1)
        j = np.arange(len(k))
        distance = r[k] + .5*d[j,k]/np.maximum(1e-9, d[j,k]-d[j,k+1])
        usable &= (distance > .7*radius) & (distance < 1.25*radius)
        widths.append(distance[:AXES] + distance[AXES:])
    valid = usable[:AXES] & usable[AXES:]
    count = int(valid.sum())
    strict = int((unique[:AXES] & unique[AXES:]).sum())
    if count < .9*AXES:
        return dict(valid_axes=count, unique_axes=strict)
    paired = np.array(widths)[:,valid]*pitch
    medians = np.median(paired,axis=1)
    middle = float(medians[1])
    spread = np.ptp(np.percentile(paired[1],[10,90])) / middle
    return dict(valid_axes=count, unique_axes=strict, chord_um=middle,
                threshold_span=float(np.ptp(medians)/middle),
                angular_span=float(spread))


def check(image, pitch_um, *, detector, charging, etd_charging=None):
    """Hold a stable clean BSE estimate for review. Never release a charged frame.

    repeat_bse_after_clear means one fresh, lower-dose BSE detail at unchanged
    position and scale once the warning clears. Recheck its state and compare.
    compare_clean_etd means a separate material-edge check is still needed.
    """
    a = np.asarray(image)
    if (detector != 'bse' or charging is not False or a.dtype != np.uint16
            or a.ndim != 2 or min(a.shape)<64 or not np.all(np.any(a, axis=1))
            or type(pitch_um) not in (int,float) or not 1e-5 <= pitch_um <= 2.
            or (etd_charging is not None and type(etd_charging) is not bool)):
        action = ('repeat_bse_after_clear' if charging is True or etd_charging is True
                  else 'acquire_clean_bse')
        return dict(status='blocked', next_action=action)
    report = dict(status='reacquire', next_action='repeat_bse_after_clear'
                  if etd_charging else 'acquire_clean_bse')
    try:
        edges = _chords(a, pitch_um)
        report.update({k:v for k,v in edges.items() if k != 'chord_um'})
        if 'chord_um' not in edges:
            return dict(report, reason='insufficient_edge_support')
        base = particle_size.measure(a, pitch_um)
    except ValueError as exc:
        return dict(report, reason=str(exc))
    diameter = base['diameter_um']
    delta = abs(edges['chord_um']/diameter - 1)
    checks = dict(primary_consistent=not base['review'], agreement=delta <= LIMIT,
                  threshold=edges['threshold_span'] <= LIMIT,
                  orientation=edges['angular_span'] <= LIMIT)
    report.update(checks=checks, method_delta=delta)
    if all(checks.values()):
        action = ('repeat_bse_after_clear' if etd_charging is True else
                  'compare_clean_etd' if etd_charging is False else 'acquire_clean_bse')
        report.update(status='hold_for_review', diameter_um=diameter, next_action=action)
    return report


def replay(paths):
    rows = []
    sources = {}
    seen = set()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            frames = [r for r in json.loads(z.read('frames.json')) if r['q']==2]
            selected = [r for r in frames if r['controls']['detector']=='bse'
                        and r['controls']['mag']>100 and r['charging'] is False]
            sources[Path(path).name] = len(selected)
            for row in selected:
                run = row['practice_run']
                if run in seen:
                    raise ValueError('Expected one detail per practice run')
                seen.add(run)
                etd = [r for r in frames if r['practice_run']==run
                       and r['controls']['detector']=='etd' and r['frame']>row['frame']]
                warning = etd[0]['charging'] if etd else None
                blob = z.read(row['file'])
                if hashlib.sha256(blob).hexdigest()!=row['sha256']:
                    raise ValueError('Frame digest mismatch')
                with Image.open(io.BytesIO(blob)) as im:
                    report = check(np.asarray(im), row['pitch_m']*1e6, detector='bse',
                                   charging=row['charging'], etd_charging=warning)
                # Compare only after the image checks. Store relative deltas only.
                held = report.pop('diameter_um',None)
                if held is not None:
                    first, = [r for r in json.loads(z.read('submissions.json'))
                              if r['q']==2 and r['practice_run']==run and r['attempt']==1]
                    report['relative_to_first'] = held*1e-6/first['answer_SI']['value']-1
                rows.append(dict(practice_run=run, bse_frame=row['frame'],
                                 etd_charging=warning, **report))
    return dict(sources=sources, axes=AXES, levels=LEVELS, minimum_support=.90,
                limit=LIMIT, counts=dict(Counter(r['status'] for r in rows)),
                scope='Clean BSE details only. No ETD pixels used. All retained measurements remain pending review.',
                edge_rule='Outermost descending crossing after averaging nine rays per 2.5 degree sector. Unique axes require exactly one crossing per side at all levels. This secondary count diagnoses interior texture.',
                development='Single-ray uniqueness failed on textured disks. Sector averaging and exterior crossings were chosen after inspecting signal traces without using submitted values. Exploratory replay.',
                repeat_bse_after_clear='Wait until charging clears, then acquire one lower-dose BSE at the same position and scale. Check for renewed charging and compare the fresh estimate.',
                metrics='Ratios are fractions. Angular span uses P90 minus P10. Threshold span uses the range of three medians. Both are divided by the 50% median. Method delta is absolute relative to the radial fit. Relative to first is signed.',
                limits='Agreement on the same image cannot rule out shared bias. First answers are not truth. Differences cannot establish a new pass rate. No repeat scans were collected.',
                samples=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+')
    print(json.dumps(replay(parser.parse_args().archives),indent=2,allow_nan=False))
