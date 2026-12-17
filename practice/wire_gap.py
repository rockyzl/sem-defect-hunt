"""Rank short dark gaps on bright vertical wires in offline SEM survey frames.

Choose a region with several parallel wires roughly 1 µm wide. The detector
uses a 1–4 row gap model from the 630× surveys. Check layer identity, the
full width of the break, and sharpness separately in a higher resolution view.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _bounds(shape, x_fraction, bounds_px):
    height, width = shape
    if bounds_px is not None:
        if x_fraction is not None:
            raise ValueError('Choose one search region')
        left, top, right, bottom = bounds_px
        if (not all(isinstance(v, (int, np.integer)) for v in bounds_px)
                or not (0 <= left < right <= width and 0 <= top < bottom <= height)):
            raise ValueError('Invalid pixel bounds')
        return left, top, right, bottom
    lo, hi = (0., 1.) if x_fraction is None else x_fraction
    if not 0 <= lo < hi <= 1:
        raise ValueError('Invalid horizontal fractions')
    return round(width*lo), 0, round(width*hi), height


def candidates(image, pitch_um, *, x_fraction=None, bounds_px=None, n=3):
    """Return up to n peaks as image_xy (zero-based column, row) and robust_z.

    Input is a uint16 or uint8 grayscale frame and pitch in µm per pixel.
    Restrict peak centers with either fractions (left, right) of frame width
    or pixel bounds (left, top, right, bottom), both half-open. By default
    search the whole frame. Nearby pixels outside the region supply context.
    Scores are local rankings, not probabilities. Noisy frames can yield peaks
    even when the wires are intact.
    """
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected a uint8 or uint16 grayscale frame')
    if not np.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError('Expected positive, finite pitch in µm per pixel')
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError('Expected a positive candidate count')
    left, top, right, bottom = _bounds(a.shape, x_fraction, bounds_px)
    rows, cols = a.shape
    if cols*pitch_um < 2.1 or left >= right:
        return []
    width = max(3, round(.99/pitch_um))
    flank = max(1, round(1.05/pitch_um))
    # Reserve real pixels for the side references, local maxima, and 8-row
    # offsets with 9-row smoothing plus a 4-row gap window. Wrapped samples
    # from np.roll must never participate in the scoring.
    margin = flank + width//2 + 3
    top, bottom = max(top, 14), min(bottom, rows-14)
    left, right = max(left, margin), min(right, cols-margin)
    if top >= bottom or left >= right:
        return []
    pad = max(12, margin)
    start = max(0, left-pad)
    strip = a[:, start:right+pad].astype(float)
    if a.dtype == np.uint16:
        strip /= 256
    wire = ndi.uniform_filter1d(strip, width, axis=1)
    ref = ndi.uniform_filter1d(wire, 9, axis=0)
    before, after = np.roll(ref, 8, axis=0), np.roll(ref, -8, axis=0)
    baseline = (before+after)/2

    def prominence(v):
        return v - (np.roll(v, flank, 1) + np.roll(v, -flank, 1))/2

    # The same bright wire must extend above and below the candidate.
    height = prominence(baseline)
    region = np.s_[top:bottom, left-start:right-start]
    amp = np.percentile(height[region], 90)
    if amp <= 0:
        return []
    centers = (height == ndi.maximum_filter1d(height, 7, axis=1))
    centers &= (height > .57*amp) & (abs(before-after) < .6*amp)
    centers &= np.minimum(prominence(before), prominence(after)) > .4*amp
    y, x = np.where(centers[region])
    if not len(y):
        return []
    y += top
    x += left-start

    # Remove scan-row shifts and penalize dark streaks extending off the wire.
    delta = baseline-wire
    side = np.maximum(np.roll(delta, flank, 1), np.roll(delta, -flank, 1))
    common = np.median(delta, axis=1, keepdims=True)
    side -= common
    score = np.zeros_like(delta)
    for length in (1, 2, 3, 4):
        d = ndi.uniform_filter1d(delta, length, axis=0)
        sample = d[y, x] - np.median(d, axis=1)[y]
        center = np.median(sample)
        sigma = max(1., 1.4826*np.median(abs(sample-center)))
        spill = ndi.uniform_filter1d(side, length, axis=0)[y, x]
        z = (sample-center-np.maximum(0, spill-1.75*sigma))/sigma
        score[y, x] = np.maximum(score[y, x], z)

    # An adjacent dark row outside the region can leak into a box average.
    # Require a drop in the candidate's own row as well.
    score[delta <= common] = 0
    # Simultaneous drops on several wires often indicate a scan boundary.
    strong = score > 3.5
    synced = (strong[:, 1:] & ~strong[:, :-1]).sum(axis=1) >= 3
    score[ndi.maximum_filter1d(synced, 5)] = 0
    # Ignore round-off from the moving averages below report precision.
    peaks = (score >= .005) & (score == ndi.maximum_filter(score, (15, 7)))
    y, x = np.where(peaks)
    out = []
    for k in np.argsort(-score[y, x], kind='stable'):
        row, col = int(y[k]), int(x[k]+start)
        # A flat peak can span several pixels.
        if any(abs(col-p['image_xy'][0]) <= 3 and abs(row-p['image_xy'][1]) <= 7
               for p in out):
            continue
        out.append(dict(image_xy=[col, row], robust_z=round(float(score[y[k], x[k]]), 2)))
        if len(out) == n:
            break
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('png', type=Path, nargs='+')
    parser.add_argument('--pitch-um', type=float, required=True)
    region = parser.add_mutually_exclusive_group()
    region.add_argument('--x-fraction', nargs=2, type=float)
    region.add_argument('--bounds-px', nargs=4, type=int)
    parser.add_argument('-n', type=int, default=3)
    args = parser.parse_args()
    for path in args.png:
        with Image.open(path) as img:
            peaks = candidates(img, args.pitch_um, x_fraction=args.x_fraction,
                               bounds_px=args.bounds_px, n=args.n)
        print(json.dumps(dict(image=path.name, peaks=peaks)))
