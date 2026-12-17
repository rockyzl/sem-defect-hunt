"""Measure one isolated circular particle on a level, high-magnification SEM frame.

Use a bright BSE disk or a closed ETD rim, with visible background on every
side. Call measure(image, pitch_um) separately for each detector. Compare
diameter_um and area_diameter_um, then compare detectors before deciding.
These geometric checks cannot establish the true material boundary.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _seed(a):
    """Find the largest isolated foreground component, filling a closed rim."""
    smooth = ndi.gaussian_filter(a, 2.)
    bg = np.median(smooth)
    noise = 1.4826 * np.median(abs(smooth - bg))
    contrast = np.percentile(smooth, 99.8) - bg
    if contrast <= 5 * noise:
        raise ValueError('No clear bright particle')
    mask = smooth > bg + max(5 * noise, .23 * contrast)
    labels, count = ndi.label(ndi.binary_fill_holes(mask))
    if not count:
        raise ValueError('No visible particle')
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    key = np.argmax(areas)
    if np.count_nonzero(areas >= .5 * areas[key]) > 1:
        raise ValueError('Several comparable particles, crop the intended one')
    component = labels == key
    y, x = ndi.center_of_mass(component)
    radius = np.sqrt(areas[key] / np.pi)
    if radius < 15:
        raise ValueError('Increase magnification for a resolved edge')
    return x, y, radius, contrast


def measure(image, pitch_um):
    """Return diameter in µm and metres, detector-plane center and diagnostics.

    Pass the native grayscale image and its µm per pixel, with tilt near zero.
    The particle should occupy roughly 15–65% of the shorter side. Center
    coordinates are zero-based column and row. area_diameter_um uses the
    thresholded component. radial_mad_fraction measures scatter of edge radii
    and is not a confidence interval. A review flag indicates an inconsistent
    outline or a difference over 4% between the two estimates.
    """
    a = np.asarray(image)
    if (a.ndim != 2 or a.dtype.kind not in 'uif' or min(a.shape) < 48
            or not np.isfinite(a).all()):
        raise ValueError('Expected a finite grayscale frame')
    if (not isinstance(pitch_um, (float, int, np.integer, np.floating))
            or isinstance(pitch_um, bool) or not np.isfinite(pitch_um) or pitch_um <= 0):
        raise ValueError('Expected a positive pixel pitch in µm')
    a = a.astype(float)
    h, w = a.shape
    x, y, radius, contrast = _seed(a)
    initial = radius
    angles = np.arange(256) * (2 * np.pi / 256)
    ux, uy = np.cos(angles), np.sin(angles)
    design = np.column_stack([np.ones_like(ux), ux, uy])

    # A misplaced center adds a first harmonic to the apparent radius.
    # Fit it jointly with the mean radius, then sample about the new center.
    for _ in range(3):
        if min(x, y, w - 1 - x, h - 1 - y) < 1.33 * radius:
            raise ValueError('Particle clipped or insufficient background margin')
        r = np.arange(.67 * radius, 1.33 * radius, .5)
        rays = ndi.map_coordinates(a, [y + uy[:, None] * r, x + ux[:, None] * r], order=1)
        smoothed = ndi.gaussian_filter1d(rays, 2., axis=0, mode='wrap')
        sigma = max(1., .025 * radius)
        slope = -ndi.gaussian_filter1d(smoothed, 2 * sigma, axis=1, order=1)
        # Falling edge excludes the rising inner boundary of a bright rim.
        peaks = slope.argmax(axis=1)
        radii = r[peaks]
        median = np.median(radii)
        mad = np.median(abs(radii - median))
        keep = abs(radii - median) <= max(4.45 * mad, .08 * radius)
        keep &= slope.max(axis=1) * 2 * sigma > .03 * contrast
        keep &= (peaks > 1) & (peaks < len(r) - 2)
        if keep.mean() < .8 or not all(piece.any() for piece in np.split(keep, 16)):
            raise ValueError('Incomplete radial edge evidence')
        radius, dx, dy = np.linalg.lstsq(design[keep], radii[keep], rcond=None)[0]
        x += dx
        y += dy

    scatter = mad / radius
    mismatch = abs(initial / radius - 1)
    if scatter > .09 or mismatch > .15:
        raise ValueError('Poor circular fit or ambiguous edge')
    diameter = float(2 * radius * pitch_um)
    return dict(diameter_um=diameter, diameter_m=diameter * 1e-6,
                diameter_px=round(float(2 * radius), 3),
                area_diameter_um=float(2 * initial * pitch_um),
                center_xy=[round(float(x), 3), round(float(y), 3)],
                radial_mad_fraction=round(float(scatter), 5),
                valid_rays=int(keep.sum()),
                review=bool(mismatch > .04 or scatter > .04))


def radial_check(bse, bse_pitch_um, etd, etd_pitch_um):
    """Cross-check a weak ETD rim with a center estimated from a BSE disk.

    Requires unchanged stage, beam shifts and orientation, same frame shape.
    The two views share a center estimate and are not independent evidence.
    """
    disk = measure(bse, bse_pitch_um)
    a = np.asarray(etd, dtype=float)
    if (a.shape != np.shape(bse) or not np.isfinite(a).all()
            or type(etd_pitch_um) not in (float, int)
            or not 0 < etd_pitch_um < math.inf):
        raise ValueError('Invalid ETD frame or scale')
    cy, cx = np.array(a.shape) / 2
    x, y = disk['center_xy']
    ratio = bse_pitch_um / etd_pitch_um
    x, y = cx + (x - cx) * ratio, cy + (y - cy) * ratio
    radius = disk['diameter_um'] / (2 * etd_pitch_um)
    if radius < 15 or min(x, y, 2*cx-1-x, 2*cy-1-y) < 1.5 * radius:
        raise ValueError('Insufficient ETD margin or scale')
    theta = np.arange(360)[:, None] * np.pi / 180
    rv = np.arange(.6 * radius, 1.5 * radius, .33)
    rays = ndi.map_coordinates(a, [y + np.sin(theta)*rv, x + np.cos(theta)*rv], order=1)
    profile = ndi.gaussian_filter1d(rays.mean(axis=0), 6)
    slope = np.gradient(profile)
    foot = int(slope.argmin())
    if (not .8 * radius < rv[foot] < 1.2 * radius or
            profile.max() - profile[-1] <= 5 * np.std(profile[-10:]) or
            slope[foot] >= 0):
        raise ValueError('No consistent ETD outer edge')
    estimate = float(2 * rv[foot] * etd_pitch_um)
    return dict(bse_um=disk['diameter_um'], etd_um=estimate,
                mean_um=(estimate + disk['diameter_um']) / 2,
                review=bool(disk['review'] or abs(estimate/disk['diameter_um'] - 1) > .08))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('png', type=Path)
    parser.add_argument('--pitch-um', type=float, required=True)
    args = parser.parse_args()
    with Image.open(args.png) as frame:
        print(json.dumps(measure(frame, args.pitch_um), allow_nan=False))
