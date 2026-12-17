"""Rank short dark breaks in M4 at 630x."""
from scipy import ndimage as nd
import numpy as np


def candidates(a, t, n=3):
    """Return (frame, x_pixel, y_pixel, robust_z) with subimage offsets restored."""
    pitch = t['pitch']
    x0 = round(512 + (-489-t['xy'][0])/pitch)
    x1 = round(512 + (-447-t['xy'][0])/pitch)
    y = np.arange(a.shape[0])
    stage_y = t['xy'][1] + (384-y)*pitch
    valid = (y > 18) & (y < len(y)-12) & (stage_y > -148) & (stage_y < 244)
    # Estimate the surrounding wire at each pixel from two flanking bands.
    strip = a[:,x0-12:x1+12]
    w = max(3, round(.99/pitch))
    wire = nd.uniform_filter1d(strip,w,axis=1)
    ref = nd.uniform_filter1d(wire,9,axis=0)
    before, after = np.roll(ref,8,axis=0), np.roll(ref,-8,axis=0)
    baseline = .5*(before+after)
    half = round(1.05/pitch)
    def prominence(v):
        return v - .5*(np.roll(v,half,1)+np.roll(v,-half,1))
    height = prominence(baseline)
    # Retain the local maxima on bright lines, exclude partial ends.
    centers = height == nd.maximum_filter1d(height,7,axis=1)
    centers[:,:12] = centers[:,-12:] = False
    if not np.any(valid) or not strip.size:
        return []
    amp = np.percentile(height[valid],90)
    centers &= (height > .57*amp) & valid[:,None] & (abs(before-after)<.6*amp)
    centers &= np.minimum(prominence(before),prominence(after)) > .4*amp
    # Subtract a robust common intensity shift from each scan row.
    delta = baseline-wire
    iy, ix = np.where(centers)
    if not len(iy):
        return []
    # Filter short dark horizontal streaks that spill beyond the wire.
    side = np.maximum(np.roll(delta,-half,1),np.roll(delta,half,1))
    common = np.median(delta,axis=1)[:,None]
    side -= common
    score = np.zeros_like(delta)
    for length in (1,2,3,4):
        d = nd.uniform_filter1d(delta,length,axis=0)
        m = np.median(d,axis=1)
        d -= m[:,None]
        sample = d[iy,ix]
        center = np.median(sample)
        sigma = max(1.,1.4826*np.median(abs(sample-center)))
        spill = nd.uniform_filter1d(side,length,axis=0)[iy,ix]
        z = (sample-center-np.maximum(0,spill-1.75*sigma))/sigma
        score[iy,ix] = np.maximum(score[iy,ix],z)
    # Field boundaries and changes in sample charging affect many wires together.
    synced = np.sum(score>3.5,axis=1) >= 3
    score[nd.maximum_filter1d(synced,5)] = 0
    peaks = (score>0) & (score==nd.maximum_filter(score,(15,7)))
    rows, cols = np.where(peaks)
    order = np.argsort(score[rows,cols])[::-1][:n]
    return [(t['frame'], int(cols[k]+x0-12), int(rows[k]), round(float(score[rows[k],cols[k]]),2)) for k in order]
