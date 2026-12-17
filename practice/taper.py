"""Offline Q9 measurement on a high-resolution, untilted InLens test array.

Each dark pillar top seeds its own radial profiles. The first steep rise and
the last steep drop into background approximate the top and base radii. A
bright ridge inside the wall can otherwise masquerade as the base. The
dispersion measures repeatability within one frame. Detector-dependent edge
offsets, scale errors and the assumed frustum geometry remain uncalibrated.
"""
import argparse
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree


HEIGHT_UM = .6
SECTORS = 16


def _tops(blurred, threshold):
    bright = blurred > threshold
    holes = ndimage.binary_fill_holes(bright) & ~bright
    labels, _ = ndimage.label(holes)
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if min(h, w) < max(18, .8 * max(h, w)):
            continue
        y, x = np.nonzero(labels[ys, xs] == i)
        if len(x) >= .65 * w * h:
            yield ys.start + y.mean(), xs.start + x.mean(), math.sqrt(len(x) / math.pi)


def _profiles(image, y, x, limit):
    # Average rays within small sectors to preserve a slightly faceted rim.
    theta = np.arange(SECTORS * 32)[:, None] * (2 * np.pi / (SECTORS * 32))
    r = np.arange(limit)
    rays = ndimage.map_coordinates(image, [y + np.sin(theta) * r, x + np.cos(theta) * r],
                                   order=1)
    profiles = rays.reshape(SECTORS, 32, limit).mean(axis=1)
    return ndimage.gaussian_filter1d(profiles, 1.25, axis=1)


def _peak(g, seed):
    """Subpixel extremum of the gradient near an intensity crossing."""
    start = max(1, seed - 5)
    i = start + np.argmax(g[start:min(seed + 6, len(g) - 1)])
    left, center, right = g[i-1:i+2]
    if center <= max(left, right):
        return i, float(i)
    return i, float(i + .5 * (right - left) / (2 * center - left - right))


def _edges(p, radius, spread):
    core = np.median(p[:int(.65 * radius)])
    background = np.median(p[-6:])
    contrast = p.max() - max(core, background)
    if contrast < .4 * spread or abs(core - background) > .4 * contrast:
        return
    # The outer rim can be considerably dimmer than the inner ridge.
    first = np.argmax(p > core + .5 * contrast)
    last = len(p) - 1 - np.argmax(p[::-1] > background + .2 * contrast)
    g = np.gradient(p)
    i, top = _peak(g, first)
    j, base = _peak(-g, last)
    if not .7 * radius < top < 1.4 * radius or j - i < 10 or j + 5 >= len(p):
        return
    # Reject a diffuse halo, a gap between unrelated rings, or a bright
    # shoulder with substantial wall signal still outside the proposed base.
    slope = min(g[i], -g[j]) / contrast
    if (slope < .045 or slope * (base - top) < 3
            or p[i+4:j-3].min() < background + .05 * contrast
            or p[j+5:].max() > background + .15 * contrast):
        return
    return top, base


def _pillar(image, center, spacing, spread, pitch):
    y, x, radius = center
    h, w = image.shape
    # Stop before the image boundary or the next pillar's half-cell.
    limit = int(min(spacing / 2, y, x, h - y, w - x))
    if limit < radius + 15:
        return
    pairs = [edges for p in _profiles(image, y, x, limit)
             if (edges := _edges(p, radius, spread)) is not None]
    if len(pairs) < 3 * SECTORS // 4:
        return
    top, base = np.array(pairs).T
    widths = base - top
    for values in (top, base, widths):
        middle = np.median(values)
        if np.percentile(np.abs(values - middle), 75) > .1 * middle:
            return
    angles = np.arctan(widths * pitch / HEIGHT_UM)
    angle = np.median(angles)
    return dict(center_xy_px=[float(x), float(y)], sectors=len(pairs),
                top_radius_px=float(np.median(top)), base_radius_px=float(np.median(base)),
                radial_diff_um=float(np.median(widths) * pitch), angle_rad=float(angle),
                sector_mad_rad=float(np.median(np.abs(angles - angle))))


def estimate(image, pitch_um):
    """Use grayscale detector values and µm/pixel. Abstain with angle_rad=None."""
    a = np.asarray(image, dtype=float)
    if a.ndim != 2 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("Expected a nonempty finite grayscale image")
    if not math.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError("Expected a positive finite pixel pitch in µm")
    blurred = ndimage.gaussian_filter(a, 2)
    low, high = np.percentile(blurred, [10, 95])
    spread = high - low
    centers = list(_tops(blurred, low + .4 * spread)) if spread > 0 else []
    pillars = []
    if len(centers) >= 3:
        xy = np.asarray(centers)[:, :2]
        distances, _ = cKDTree(xy).query(xy, k=2)
        for center, spacing in zip(centers, distances[:, 1]):
            pillar = _pillar(a, center, spacing, spread, pitch_um)
            if pillar:
                pillars.append(pillar)
    diagnostics = dict(n_holes=len(centers), n_pillars=len(pillars), pillars=pillars,
                       pillar_mad_rad=None)
    result = dict(ready=False, angle_rad=None, diagnostics=diagnostics)
    if len(pillars) < max(3, len(centers) / 2):
        diagnostics["reason"] = "insufficient resolved pillars"
        return result
    angles = np.array([pillar["angle_rad"] for pillar in pillars])
    angle = float(np.median(angles))
    deviations = np.abs(angles - angle)
    diagnostics["pillar_mad_rad"] = float(np.median(deviations))
    if deviations.max() > .1 * angle:
        diagnostics["reason"] = "inconsistent pillar angles"
        return result
    diagnostics["reason"] = "resolved edges agree"
    return dict(ready=True, angle_rad=angle, diagnostics=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--pitch-um", type=float, required=True, help="µm per pixel")
    args = parser.parse_args()
    with Image.open(args.image) as frame:
        print(json.dumps(estimate(frame, args.pitch_um), indent=2, allow_nan=False))
