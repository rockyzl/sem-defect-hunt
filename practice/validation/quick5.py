"""Read-only Q5 imaging suggestions after common calibration frames 0..9.

Run python -B quick5.py R. Uses only the requested sample's scan records
and native images. No instrument, submission or historical answer access.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from corner_optics import corner_height, estimate_stig
from strip_particle import survey_spots

ETD = dict(mag=2760, detector='etd', spot=1, dwell_us=2, contrast=30, brightness=-4, hv=2000)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(run):
    folder = HERE / f'q5r{run}'
    trace = folder / 'trace.jsonl'
    rows = []
    if trace.is_file():
        with trace.open() as f:
            for line in f:
                if '"cmd"' not in line or '"image"' not in line:
                    continue
                row = json.loads(line)
                require(row['n'] == 5 and row['r'] == run and row['frame'] == len(rows),
                        'Check the frame number and specimen for a mismatch.')
                rows.append(row)
    n = len(rows)
    require(n >= 10, 'Acquire frames 0–9 using the standard sequence.')
    require(n <= 12, 'Additional scans are present. Review the current field manually.')

    def image(i):
        p = (folder / rows[i]['image']).resolve()
        require(p.parent == folder and p.suffix == '.png', 'Unexpected image path.')
        with Image.open(p, formats=['PNG']) as im:
            a = np.asarray(im)
        require(a.shape == (768, 1024) and a.dtype == np.uint16 and np.ptp(a) > 0,
                f'Frame {i} is not a valid original image.')
        return a

    return plan_rows(rows, image)


def plan_rows(rows, image):
    n = len(rows)
    require(10 <= n <= 12, 'Expected 10 to 12 frames')
    if n == 10:
        r = rows[0]
        require(r['mag'] == 225 and r['det'] == 'bse' and abs(r['tilt']) < .01
                and math.dist(r['xy'], (-420, 50)) < 1, 'The first frame does not match the expected M3 strip geometry.')
        spots = survey_spots(image(0), bounds_px=(471, 26, 552, 742), n=3)
        require(spots, 'No M3 candidate was detected. Recheck the first frame.')
        xy = spots[0]['image_xy']
        scores = [p['signal_8bit'] for p in spots]
        require(scores[0] >= 26 and (len(scores) == 1 or scores[0] >= 1.25*scores[1]),
                f'Candidate signals are weak or similar. Inspect the first frame manually {spots}.')
        require(rows[1]['mag'] == 630 and abs(rows[1]['tilt'] - 30) < .01,
                'The expected tilted-corner calibration is missing.')
        focus = round(30 - corner_height(image(1), rows[1]['pitch']) / 1000, 4)
        require(29.5 < focus < 30.5, 'The estimated focus is outside the expected range.')
        for i, pair in enumerate(((0,0),(.48,0),(-.48,0),(0,.48),(0,-.48)), 5):
            c = rows[i]['cmd']
            require(rows[i]['det'] == 'etd' and rows[i]['mag'] == 6100
                    and (c['stigX'], c['stigY']) == pair, 'The astigmatism scan order is incorrect.')
        stig = estimate_stig([image(i) for i in range(5, 10)])
        bse = dict(focus_mm=focus, detector='bse', spot=3, dwell_us=2.5, brightness=4,
                   contrast=46, frame=0, pixel=xy, mag=2450, hv=4800,
                   stigX=stig['stigX'], stigY=stig['stigY'])
        return dict(scans=[bse, ETD], reason=f'A bright M3 spot spans multiple rows at {xy}, with scores {scores}. Zoom in to verify both contacts.')

    require(rows[10]['det'] == 'bse' and rows[10]['mag'] == 2450, 'Frame 10 does not match the expected BSE view.')
    if n == 11:
        return dict(scans=[ETD], reason='Keep the field centered and verify both contacts with ETD.')
    return detail(rows, image)


def detail(rows, image):
    b, e = rows[10:12]
    require(e['det'] == 'etd' and e['mag'] == 2760 and math.dist(b['xy'], e['xy']) < .01
            and all(abs(t['tilt']) < .01 and abs(t['pitch']*t['mag']*1024/127000-1) < .002
                    for t in (b, e)), 'The two views differ in geometry or magnification.')
    # Metal appears brighter than both the wiring and substrate. Check that
    # the largest bright island is compact and crosses a full horizontal gap.
    crop = image(10)[294:474, 422:602].astype(float) / 256
    profile = np.median(crop, axis=1)
    low, high = np.percentile(profile, [20, 80])
    require(high - low > 20, 'BSE did not resolve the horizontal traces.')
    sm = ndi.gaussian_filter(crop, 1.2)
    labels, count = ndi.label(sm > high + .22*(high-low))
    require(count > 0, 'The BSE frame shows no bright metal particle.')
    sizes = np.bincount(labels.ravel())[1:]
    require(np.count_nonzero(sizes > sizes.max()*.4) == 1, 'Several bright spots appear in BSE. Inspect the frame manually.')
    yy, xx = np.nonzero(labels == sizes.argmax()+1)
    width, height = np.ptp(xx)+1, np.ptp(yy)+1
    require(16 <= min(width, height) and max(width, height) <= 65
            and max(width,height) <= 1.32*min(width,height)
            and len(xx) >= .55*height*width, 'The BSE spot fails the circular particle check.')
    x, y = int(round(xx.mean())), int(round(yy.mean()))
    require(30 <= x < 150 and 30 <= y < 150, 'The spot is too far from the center. Check both views.')
    gaps = ndi.find_objects(ndi.label(profile < (low+high)/2)[0])
    require(len(gaps) >= 4, 'Evidence for the gap between traces is insufficient.')
    gap = next((s for (s,) in gaps if s.start <= y < s.stop), None)
    require(gap is not None and gap.stop-gap.start >= 3 and yy.min() <= gap.start-2
            and yy.max() >= gap.stop+1 and sm[gap.start-1:gap.stop+1,x].min() > high,
            'BSE does not confirm a bridge across adjacent traces.')

    # Project the BSE centre into ETD. Fit offsets from a radial edge scan,
    # requiring support in all four quadrants to reject straight line edges.
    scale = b['pitch']/e['pitch']
    x0 = 511.5 + (xx.mean()-89.5)*scale
    y0 = 383.5 + (yy.mean()-89.5)*scale
    radius = math.sqrt(len(xx)/math.pi)*scale
    etd = ndi.gaussian_filter(image(11).astype(float)/256, .8)
    theta = np.arange(120)*(np.pi/60)
    c, s = np.cos(theta), np.sin(theta)
    def radial(r):
        return ndi.map_coordinates(etd, [y0+s[:,None]*r, x0+c[:,None]*r], order=1)
    radii = radius + np.arange(-4, 5, .25)
    contrast = radial(radii-1.25) - radial(radii+1.25)
    k = contrast.argmax(axis=1)
    ok = (contrast.max(axis=1)>60) & (k>1) & (k<len(radii)-2)
    require(ok.sum() >= 85 and ok.reshape(4,30).sum(1).min() >= 15,
            'ETD lacks a complete high-contrast outer edge.')
    angles = np.column_stack((c[ok], s[ok], np.ones(ok.sum())))
    fitted = np.linalg.lstsq(angles, radii[k[ok]], rcond=None)[0]
    dx, dy, r = fitted
    err = np.percentile(abs(radii[k[ok]] - angles@fitted), 90)
    require(err < 2 and math.hypot(dx,dy) < 2.5 and 2*r >= 20,
            'The ETD circle fit has excessive residuals or disagrees with the BSE center.')
    return dict(pixel=[round(float(x0+dx+.5),2), round(float(y0+dy+.5),2)],
                reason=f'The BSE particle spans the gap. ETD diameter {2*r:.1f} px, rim support {ok.sum()}/120, '
                       f'center difference {math.hypot(dx,dy)*e["pitch"]:.3f} µm. Verify the M3 layer and both contacts manually.')


if __name__ == '__main__':
    try:
        result = plan(int(sys.argv[1]))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        result = dict(hold=str(exc) if type(exc) is ValueError else 'Check for incomplete records or images.')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
