"""Offline Q9 diagnostic. Compare the inner peak to the final outward fall.

A high-magnification frame should contain one complete, untilted pillar.
This estimate can be biased by the detector, background and focus. It is
for comparison across distinct pillars, never a submission decision.
"""
import argparse
import json
import math

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

if __package__:
    from . import taper
else:
    import taper


def _sector(profile, radius, spread, sigma):
    # Smooth at a common physical scale across magnifications. Work outwards
    # from the central disk. The strongest fall can be inside the wall.
    p = gaussian_filter1d(profile, sigma)
    inner = np.median(p[:int(.65 * radius)])
    background = np.median(p[-max(5, round(4 * sigma)):])
    if abs(background - inner) > .25 * spread:
        return
    peak = int(np.argmax(p))
    height = p[peak] - background
    if not .7 * radius < peak < 1.5 * radius or height < .5 * spread:
        return
    last = int(np.flatnonzero(p > background + .12 * height)[-1])
    window = math.ceil(2 * sigma)
    if last + 2 * window >= len(p) or last - window <= peak:
        return
    g = np.gradient(p)
    left = last - window
    foot = left + int(np.argmin(g[left:last + window + 1]))
    if (foot == left or foot == last + window or -g[foot] * sigma < .045 * height
            or np.min(p[peak:foot]) < background + .04 * height):
        return
    return peak, foot


def measure(image, pitch_um):
    """Return a per-frame candidate or None. pitch_um is in µm per pixel."""
    a = np.asarray(image, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError('Expected a finite, nonempty grayscale frame')
    if not math.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError('Invalid pixel pitch')
    result = dict(angle_rad=None, n_sectors=0, reason='expected one complete pillar')
    if not .0001 <= pitch_um <= .003:
        return {**result, 'reason': 'outside diagnostic scale'}
    blurred = gaussian_filter(a, 2)
    lo, hi = np.percentile(blurred, [10, 95])
    centers = list(taper._tops(blurred, lo + .4 * (hi - lo))) if hi > lo else []
    if len(centers) != 1:
        return result
    y, x, radius = centers[0]
    limit = int(min(y, x, a.shape[0] - y, a.shape[1] - x))
    sigma = max(1., .003 / pitch_um)
    if radius < 5 * sigma or limit < radius + 6 * sigma:
        return result
    pairs = [v for p in taper._profiles(a, y, x, limit)
             if (v := _sector(p, radius, hi - lo, sigma)) is not None]
    result.update(n_sectors=len(pairs), reason='too few sectors')
    if len(pairs) < 3 * taper.SECTORS // 4:
        return result
    peaks, feet = np.array(pairs).T
    widths = feet - peaks
    width = float(np.median(widths))
    mad = float(np.median(np.abs(widths - width)))
    result.update(median_width_px=width, mad_px=mad)
    if width <= 3 * sigma or mad > .1 * width:
        return {**result, 'reason': 'unstable or unresolved width'}
    result.update(angle_rad=math.atan(width * pitch_um / taper.HEIGHT_UM),
                  reason='candidate for cross-frame review')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--pitch-um', required=True, type=float)
    args = parser.parse_args()
    with Image.open(args.image) as im:
        print(json.dumps(measure(im, args.pitch_um), allow_nan=False))
