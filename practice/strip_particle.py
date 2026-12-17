"""Offline survey of bright spots among horizontal features in BSE images.

Call rank(frame, 'm3', bounds_px=(left, top, right, bottom)) on the M3 strip
or rank(frame, 'comb', ...) separately on each group of interleaved teeth.
Choose a rectangle spanning several gaps. The expected spot is about 2–5 px
across at survey scale. Positions are zero-based image indices. A strong
peak warrants a closer view. Check contact with both wires (M3), or isolation
and size (comb), as well as focus and centering, in that view.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _mad(a, axis=None):
    return 1.4826 * np.median(np.abs(a), axis=axis)


def _gaps(strip, mode):
    """Separate dark and bright rows, excluding ends and clipped gaps."""
    profile = np.median(strip, axis=1)
    threshold = np.mean(np.percentile(profile, [10, 90]))
    for _ in range(5):
        dark = profile <= threshold
        if dark.all() or not dark.any():
            return None
        low, high = np.median(profile[dark]), np.median(profile[~dark])
        threshold = (low + high) / 2
    residual = strip - profile[:, None]
    noise = _mad(residual, axis=1)
    contrast = high - low
    if contrast <= np.median(noise):
        return None

    # Near the ends of the comb only alternate teeth may be present.
    # Discard columns inconsistent with the repeating row pattern.
    amplitude = np.median(strip[~dark], axis=0) - np.median(strip[dark], axis=0)
    columns = ndi.binary_erosion(amplitude > .7 * contrast, iterations=5)
    rows = np.zeros(len(strip), dtype=bool)
    runs = {}
    labels, _ = ndi.label(dark)
    for key, (sl,) in enumerate(ndi.find_objects(labels), start=1):
        if not sl.start or sl.stop == len(strip):
            continue
        width = sl.stop - sl.start
        trim = max(1, round(.15 * width)) if mode == 'comb' else 0
        if width <= 2 * trim:
            continue
        runs[key] = (sl.start, sl.stop)
        rows[sl.start + trim:sl.stop - trim] = True
    rows[:5] = rows[-5:] = False
    if len(runs) < 2 or not columns.any() or not rows.any():
        return None

    # Brighter rows can be much noisier. Pool MADs by class so that a
    # narrow ROI or a single bright streak cannot set the local noise floor.
    sigma = np.where(dark, np.median(noise[dark]), np.median(noise[~dark]))
    normalized = residual / np.maximum(sigma, .02 * contrast)[:, None]
    return normalized, rows[:, None] & columns, labels, runs


def _footprint(z, y, x):
    """Measure a connected patch of excess signal around a filtered peak."""
    patch = z[y-5:y+6, x-5:x+6]
    core = patch[4:7, 4:7]
    mask = patch >= max(2., .25 * core.max())
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    seed = labels[4:7, 4:7].flat[core.argmax()]
    if not seed:
        return None
    yy, xx = np.where(labels == seed)
    width, height = int(np.ptp(xx) + 1), int(np.ptp(yy) + 1)
    # A hot pixel and a long one-row scan streak can both beat a real
    # particle on brightness alone. Require compact support in both axes.
    if (len(xx) < 4 or min(width, height) < 2 or max(width, height) > 7
            or max(width, height) > 2.5 * min(width, height)
            or min(xx.min(), yy.min()) == 0
            or max(xx.max(), yy.max()) == 10):
        return None
    return width, height, int(y + yy.min() - 5), int(y + yy.max() - 5)


def survey_spots(image, *, bounds_px, n=3):
    """Propose magnification targets if thin M3 gaps are undersampled.

    Raw 16-bit or native high-byte 8-bit values, with fixed detector gain.
    The returned signal uses 8-bit units. This intentionally makes *no*
    claim about electrical contact. Require a separate high-magnification
    check of both wire edges. Flat and single-scanline artifacts may survive.
    """
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected 8/16-bit grayscale detector image')
    if not _integer(n) or n < 1 or not isinstance(bounds_px, (tuple, list)) or len(bounds_px) != 4:
        raise ValueError('Expected four bounds and positive n')
    l, t, r, b = bounds_px
    if not (all(_integer(i) for i in bounds_px) and 0 <= l < r <= a.shape[1]
            and 0 <= t < b <= a.shape[0] and min(r-l, b-t) >= 10):
        raise ValueError('Invalid region')
    strip = a[t:b, l:r].astype(float) / (256 if a.dtype == np.uint16 else 1)
    strip -= np.median(strip, axis=1)[:, None]
    d = ndi.gaussian_filter(strip, .8)
    # Discount response spread along the entire row, then look for
    # support from at least one neighboring scan line.
    score = d - .9 * np.maximum(0, ndi.uniform_filter1d(d, 9, axis=1) - .6*d)
    score[1:-1] = np.minimum(score[1:-1], 1.6*np.maximum(d[:-2], d[2:]))
    score[[0, -1]] = 0
    yy, xx = np.where((score == ndi.maximum_filter(score, (10, 8))) & (score > 0))
    take = np.argsort(-score[yy, xx], kind='stable')[:n]
    return [dict(image_xy=[int(l+xx[i]), int(t+yy[i])],
                 signal_8bit=round(float(score[yy[i], xx[i]]), 2)) for i in take]


def rank(image, mode, *, bounds_px=None, n=5):
    """Return a JSON-compatible survey report with up to n distinct peaks.

    The image must be a finite grayscale array or PIL image. bounds_px is a
    half-open (left, top, right, bottom) box, defaulting to the entire image.
    The detector uses only pixels inside the box, reserving a 5 px margin.
    For each candidate, image_xy is [column, row] in the original image,
    gap_y is a half-open row range, and support_px measures the residual
    footprint [width, height], not the particle's calibrated diameter.

    robust_z compares the local band-pass response to the gap background.
    The cutoffs are survey heuristics, not probabilities. no_stripes means
    no usable geometry, no_signal means no surviving peaks, and weak means
    the best peak is below 6. A strong peak becomes ambiguous if another
    peak reaches 6 or 80% of the best score, even if n=1. A blank area does
    not rule out a particle elsewhere or below the survey resolution.
    """
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype.kind not in 'uif' or not np.isfinite(a).all():
        raise ValueError('Expected a finite grayscale image')
    if mode not in ('m3', 'comb') or not _integer(n) or n < 1:
        raise ValueError('Expected mode m3 or comb and a positive integer n')
    h, w = a.shape
    box = (0, 0, w, h) if bounds_px is None else bounds_px
    if np.ndim(box) != 1 or len(box) != 4 or not all(_integer(i) for i in box):
        raise ValueError('Expected four integer pixel bounds')
    left, top, right, bottom = map(int, box)
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError('Invalid pixel bounds')
    strip = a[top:bottom, left:right].astype(float)
    result = dict(mode=mode, status='no_stripes', candidates=[],
                  gaps=0, rejected_shape=0, rejected_gap=0)
    if min(strip.shape) < 13:
        return result
    geometry = _gaps(strip, mode)
    if geometry is None:
        return result
    z, valid, labels, runs = geometry
    result.update(status='no_signal', gaps=len(runs))

    response = ndi.gaussian_filter(z, .8) - ndi.gaussian_filter(z, 2.25)
    response -= np.median(response[valid])
    # Floor near the white-noise gain of this filter for quantized frames.
    response /= max(.25, _mad(response[valid]))
    yy, xx = np.where(valid & (response >= 3.5)
                      & (response == ndi.maximum_filter(response, 5)))
    peaks = result['candidates']
    for i in np.argsort(-response[yy, xx], kind='stable'):
        y, x = int(yy[i]), int(xx[i])
        support = _footprint(z, y, x)
        if support is None:
            result['rejected_shape'] += 1
            continue
        width, height, first, last = support
        start, stop = runs[labels[y]]
        covers = first <= start and last >= stop - 1
        # A comb particle should leave dark clearance on both sides.
        inside = start < first and last < stop - 1
        if not (covers if mode == 'm3' else inside):
            result['rejected_gap'] += 1
            continue
        col, row = left + x, top + y
        if any(abs(col - p['image_xy'][0]) <= 3 and abs(row - p['image_xy'][1]) <= 3
               for p in peaks):
            continue
        peaks.append(dict(image_xy=[col, row], robust_z=round(float(response[y, x]), 2),
                          support_px=[width, height], gap_y=[top + start, top + stop]))
    if peaks:
        best = peaks[0]['robust_z']
        if best < 6:
            result['status'] = 'weak'
        elif len(peaks) > 1 and peaks[1]['robust_z'] >= min(6., .8 * best):
            result['status'] = 'ambiguous'
        else:
            result['status'] = 'strong'
    result['candidates'] = peaks[:n]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('m3', 'comb'))
    parser.add_argument('png', type=Path, nargs='+')
    parser.add_argument('--bounds-px', nargs=4, type=int)
    parser.add_argument('-n', type=int, default=5)
    args = parser.parse_args()
    for path in args.png:
        with Image.open(path) as frame:
            report = rank(frame, args.mode, bounds_px=args.bounds_px, n=args.n)
        print(json.dumps(dict(image=path.name, **report)))
