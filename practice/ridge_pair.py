"""Offline Q9 estimate for one complete, untilted pillar with two visible rims.

Measure local maximum to local maximum. The outward drop validates the second
ridge but does not supply its position. Sector variation measures repeatability
on one pillar and cannot reveal shared detector bias.
"""
import argparse
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import find_peaks

if __package__:
    from . import taper
else:
    import taper


def _pair(profile, radius, spread):
    p = ndimage.gaussian_filter1d(profile, 1.4)
    core = np.median(p[:int(.7 * radius)])
    peaks, _ = find_peaks(p, prominence=.07 * spread)
    top = next((i for i in peaks if .75 * radius < i < 1.4 * radius
                and p[i] > core + .7 * spread), None)
    if top is None:
        return
    # Demand a resolved peak followed by a sharp drop back to dark background.
    # The minimum separation and drop window are in pixels at the smoothing scale.
    gradient = np.gradient(p)
    for base in peaks[::-1]:
        if base <= top + 10:
            break
        if base + 14 >= len(p):
            continue
        if (p[base] - p[base+6:base+15].min() >= .24 * spread
                and gradient[base:base+10].min() <= -.035 * spread
                and p[base+10:base+15].mean() <= core + .25 * spread):
            return top, base


def estimate(image, pitch_um):
    """Return radians or abstain. Supply a grayscale frame and µm per pixel."""
    a = np.asarray(image, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite grayscale image")
    if not math.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError("Expected a positive finite pitch in µm per pixel")
    blurred = ndimage.gaussian_filter(a, 2)
    low, high = np.percentile(blurred, [10, 95])
    spread = high - low
    centers = list(taper._tops(blurred, low + .4 * spread)) if spread > 0 else []
    diagnostics = dict(n_holes=len(centers), n_sectors=0, sector_mad_rad=None)
    result = dict(ready=False, angle_rad=None, diagnostics=diagnostics)
    if len(centers) != 1:
        diagnostics["reason"] = "expected one complete pillar top"
        return result
    y, x, radius = centers[0]
    limit = int(min(y, x, a.shape[0] - y, a.shape[1] - x))
    pairs = [pair for p in taper._profiles(a, y, x, limit)
             if (pair := _pair(p, radius, spread)) is not None] if limit > radius + 15 else []
    diagnostics.update(center_xy_px=[float(x), float(y)], n_sectors=len(pairs))
    if len(pairs) < 3 * taper.SECTORS // 4:
        diagnostics["reason"] = "insufficient sectors with two resolved ridges"
        return result
    tops, bases = np.array(pairs).T
    widths = bases - tops
    angles = np.arctan(widths * pitch_um / taper.HEIGHT_UM)
    diagnostics["sector_mad_rad"] = float(np.median(np.abs(angles - np.median(angles))))
    for values in (tops, bases, widths):
        middle = np.median(values)
        if np.percentile(np.abs(values - middle), 75) > .1 * middle:
            diagnostics["reason"] = "inconsistent ridge locations"
            return result
    diff = float(np.median(widths) * pitch_um)
    diagnostics.update(top_peak_px=float(np.median(tops)), base_peak_px=float(np.median(bases)),
                       radial_diff_um=diff, reason="consistent ridge pairs")
    return dict(ready=True, angle_rad=math.atan(diff / taper.HEIGHT_UM), diagnostics=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--pitch-um", type=float, required=True, help="µm per pixel")
    args = parser.parse_args()
    with Image.open(args.image) as frame:
        print(json.dumps(estimate(frame, args.pitch_um), indent=2, allow_nan=False))
