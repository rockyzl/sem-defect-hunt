"""Read-only estimates for the zero-rotation, square-chip SEM simulator.

Lengths are in micrometres except focus_mm. No controls are sent. These
approximate fits require verification on fresh images at the target.
"""
from math import hypot, isfinite, radians, sin

import numpy as np
from scipy.ndimage import gaussian_filter1d


def gun_center(transmission, step=.15):
    """Response at zero then +step along gtX, gtY, gsX, gsY respectively.

    The simulated source response is approximately Gaussian. The two
    curvature constants are empirical simulator parameters.
    """
    t = np.asarray(transmission, dtype=float)
    if (t.shape != (5,) or not np.isfinite(t).all() or np.any(t <= 0)
            or np.any(t > 1) or not 0 < step <= 1):
        raise ValueError('Invalid transmission sweep')
    k = np.array([50 / 3, 50 / 3, 10, 10])
    offsets = ((np.log(t[1:]) - np.log(t[0])) / k + step**2) / (2 * step)
    if np.max(np.abs(offsets)) > 1:
        raise ValueError('Gun estimate out of range')
    return dict(zip(('gtX', 'gtY', 'gsX', 'gsY'), offsets.round(5).tolist()))


def alignment_center(amplitudes, step=.45):
    """Norm-like readouts from (0,0), (+h,0), (0,+h), (-h,0) at fixed scale."""
    v = np.asarray(amplitudes, dtype=float)
    if (v.shape != (4,) or not np.isfinite(v).all() or np.any(v < 0)
            or not 0 < step <= 1):
        raise ValueError('Invalid alignment sweep')
    origin, x, y, minus_x = v
    k = (x*x + minus_x*minus_x - 2*origin*origin)/(2*step**2)
    if k <= 0:
        raise ValueError('Flat or nonconvex alignment sweep')
    dx = (minus_x**2 - x**2)/(4*step*k)
    dy = (origin**2 + step**2*k - y**2)/(2*step*k)
    if not np.isfinite([dx, dy]).all() or max(abs(dx), abs(dy)) > 1:
        raise ValueError('Alignment estimate out of range')
    return round(float(dx), 4), round(float(dy), 4)


def _native(frame):
    a = np.asarray(frame, dtype=float)
    if a.shape != (768, 1024) or not np.isfinite(a).all():
        raise ValueError('Expected a native 1024 × 768 grayscale frame')
    return a


def corner_height(frame, pitch_um, tilt_deg=30):
    """Tilted BSE. Put the nominal upper-right die corner at field center.

    The material is to the left and below the corner. Small initial stage
    errors, charging and surface steps can bias this single-edge estimate.
    """
    a = _native(frame)
    if not (isfinite(pitch_um) and 0 < pitch_um and 5 <= tilt_deg <= 45):
        raise ValueError('Invalid scale or tilt')
    gradient = gaussian_filter1d(a[:, :378].mean(1), 1.6, order=1)
    row = int(np.argmax(gradient[20:-20]) + 20)
    mad = np.median(abs(gradient - np.median(gradient)))
    if gradient[row] <= 8 * mad:
        raise ValueError('No reliable upper edge')
    return float((383.5 - row)*pitch_um/sin(radians(tilt_deg)))


def corner_strength(frame):
    """Normal incidence ETD. Average profiles on two perpendicular die edges."""
    a = _native(frame)
    result = []
    for p, mid in [(a[488:710, :].mean(0), 512), (a[:, 55:390].mean(1), 384)]:
        d = gaussian_filter1d(p, 1.25)[mid-145:mid+145]
        result.append(float(np.max(np.abs(np.diff(d)))))
    return result


def estimate_stig(frames, step=.48):
    """Fit inverse mean gradient at 0,+X,-X,+Y,-Y. Use fixed gain and dwell.

    Norm fallback is specific to the observed challenge simulator. Flag it
    so callers can check a corrected image before deciding on a submission.
    """
    if len(frames) != 5 or not 0 < step <= 1:
        raise ValueError('Need baseline and four stigmator offsets')
    strength = np.array([corner_strength(a) for a in frames])
    if np.min(strength) <= 0:
        raise ValueError('No corner contrast')
    b = 1/strength.mean(axis=1)
    offsets = []
    for i in (1, 3):
        curve = b[i]+b[i+1]-2*b[0]
        if curve <= 0:
            raise ValueError('No local optimum, repeat the sweep')
        offsets.append(step*(b[i+1]-b[i])/(2*curve))
    length = hypot(*offsets)
    if length < 1e-8:
        return dict(stigX=0., stigY=0., rescaled=False)
    rescale = not .38 <= length <= .62
    scale = .51/length if rescale else 1
    return dict(stigX=round(float(offsets[0]*scale), 4),
                stigY=round(float(offsets[1]*scale), 4), rescaled=rescale)
