"""Offline BSE search for an isolated narrow dark crack on a bright gold pad.

For surveys and wider intermediate views, use bright pad interiors. At high
magnification, center the view on the candidate so that pad material occupies
most of the image. The centerline assumes one crack that does not double back.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _pad_interior(a, pitch):
    # Close narrow dark fissures before removing thin leads and pad borders.
    smooth = ndi.gaussian_filter(a, .7)
    base, bright = np.percentile(smooth, [50, 99.9])
    mask = smooth > base + .55*(bright-base)
    mask = ndi.grey_closing(mask, size=max(3, round(5/pitch)))
    mask = ndi.grey_opening(mask, size=max(5, round(20/pitch)))
    return ndi.minimum_filter(mask, size=2*max(2, round(4/pitch))+1, mode='constant')


def _trace(xy, pitch):
    # Follow the centroid of successive cross sections along the major axis.
    # Equal arc lengths on either side avoid bias toward a wider crack end.
    center = xy.mean(axis=0)
    _, _, axes = np.linalg.svd(xy-center, full_matrices=False)
    along, across = ((xy-center) @ axes.T).T
    span = float(np.ptp(along)+1)
    if (span < max(6, 5/pitch) or span < 3*np.sqrt(12*across.var()+1)
            or len(xy)/span > 1+5/pitch):
        return None
    bins = np.floor((along-along.min()) / max(1, .3/pitch)).astype(int)
    counts = np.bincount(bins)
    used = counts > 0
    def means(values):
        return np.bincount(bins, weights=values)[used] / counts[used]

    path = np.column_stack((means(along), ndi.gaussian_filter1d(means(across), 1)))
    path = path @ axes + center
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    midpoint = [round(float(np.interp(distance[-1]/2, distance, v)), 2) for v in path.T]
    return dict(image_xy=midpoint, tips_xy=path[[0, -1]].round(2).tolist(),
                span_px=round(span, 2), width_px=round(len(xy)/span, 2))


def _segments(a, pitch, pixels, level, noise, seeds=None):
    labels, _ = ndi.label(pixels, structure=np.ones((3, 3)))
    out = []
    for label, (rows, cols) in enumerate(ndi.find_objects(labels), 1):
        if (rows.start == 0 or cols.start == 0 or rows.stop == a.shape[0]
                or cols.stop == a.shape[1]):
            continue
        y, x = np.where(labels[rows, cols] == label)
        if len(x) < 5:
            continue
        x += cols.start
        y += rows.start
        if seeds is not None and np.count_nonzero(seeds[y, x]) < 3:
            continue
        item = _trace(np.column_stack((x, y)) + .5, pitch)
        if item:
            z = float((level-np.median(a[y, x]))/noise)
            item.update(contrast_z=round(z, 2), rank_score=round(z*len(x)**.5, 2))
            out.append(item)
    return out


def candidates(image, pitch_um, n=3):
    """Rank up to n dark segments in a uint8/uint16 BSE frame, pitch in µm/px.

    image_xy uses pixel centers (top-left pixel is 0.5, 0.5). tips_xy gives
    the centers of the two outermost cross sections. Use survey detections
    only to select the next view. Verify the isolated crack at high resolution
    before using its midpoint. Scores are relative to the current frame.
    """
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected a uint8 or uint16 grayscale frame')
    if not np.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError('Expected positive, finite pitch in µm per pixel')
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError('Expected a positive candidate count')
    if min(a.shape) < 8 or max(a.shape)*pitch_um < 5:
        return []
    a = a.astype(float) / (256 if a.dtype == np.uint16 else 1)
    # At intermediate magnifications there can still be several pads in the
    # frame. A field at least 100 µm across both axes extends beyond one pad.
    survey = pitch_um >= .4 or min(a.shape)*pitch_um >= 100
    mask = _pad_interior(a, pitch_um) if survey else np.ones_like(a, dtype=bool)
    if pitch_um < .4:
        # Suppress noise where there are several samples across a fissure.
        # Leave single-pixel signals in the coarse survey unsmoothed.
        a = ndi.gaussian_filter(a, max(.7, .1/pitch_um))
    if not mask.any():
        return []
    pad = a[mask]
    level = np.median(pad)
    noise = max(1., 1.4826*np.median(abs(pad-level)))
    drop = max(3.5*noise, .4*(level-np.percentile(pad, .1)))
    strong = mask & (a < level-drop)
    out = _segments(a, pitch_um, strong, level, noise)
    if not out and survey and strong.any():
        # A subpixel-width crack can spread its signal across adjacent pixels.
        # Reconnect modest dips only when at least three strong pixels support
        # the same segment. Never displace a successful first pass.
        weak = mask & (a < level-max(2.5*noise, .7*drop))
        out = _segments(a, pitch_um, weak, level, noise, seeds=strong)
    return sorted(out, key=lambda item: -item['rank_score'])[:n]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('png', type=Path)
    parser.add_argument('--pitch-um', type=float, required=True)
    parser.add_argument('-n', type=int, default=3)
    args = parser.parse_args()
    with Image.open(args.png) as img:
        print(json.dumps(candidates(img, args.pitch_um, args.n)))
