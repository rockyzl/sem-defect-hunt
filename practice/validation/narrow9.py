"""Exploratory narrow Q9 rings. Read a folder or --audit local/series/all.

The radial profile uses detector counts above the dark top. A sharp crest
followed by two falls ending below baseline suggests alternate crest-to-tail
and rise-to-tail widths. A single fall with a still-bright tail instead permits
a mid-height width check. Neither convention identifies physical truth.
This module never writes answers or submits. The development audit limits
training examples to R8–29 and never includes individual answer values.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks
if __package__:
    from . import read9, blind_audit
    from .profile9 import SETTINGS
else:
    import read9, blind_audit
    from profile9 import SETTINGS


def classify(curve, pitch, radius):
    """Work on a 2.4 nm smoothed median profile in 8-bit-equivalent units."""
    if not .5 < pitch < 1.2 or not np.isfinite(curve).all() or len(curve)<60:
        return None
    slope = np.gradient(curve)/pitch
    rise = int(np.argmax(slope[:int(radius*1.3)]))
    if not .7*radius < rise < 1.4*radius or rise < 20:
        return None
    bg = np.median(curve[:int(.65*rise)])
    peak = int(np.argmax(curve))
    amplitude = curve[peak]-bg
    if not 60 < amplitude < 150 or not 2 <= (peak-rise)*pitch <= 22:
        return None
    signal = (curve-bg)/amplitude

    def width(level):
        left = np.flatnonzero(signal[:peak] <= level)
        right = np.flatnonzero(signal[peak:] <= level)
        if not len(left) or not len(right):
            return math.inf
        i,j = left[-1],peak+right[0]
        x = i + (level-signal[i])/(signal[i+1]-signal[i])
        y = j - (level-signal[j])/(signal[j-1]-signal[j])
        return (y-x)*pitch

    if not 18 <= width(.5) <= 36:
        return None
    falls = find_peaks(-slope, height=.65, prominence=.24, distance=8/pitch)[0]
    falls = [j for j in falls if j > peak and 7 < (j-rise)*pitch < 75
             and j+20/pitch < len(curve)]
    if not falls:
        return None
    strong = max(falls, key=lambda j:-slope[j])
    outer = falls[-1]
    gap = (outer-strong)*pitch
    tail = np.median(curve[outer+int(7/pitch):outer+int(18/pitch)])-bg
    # A dark trough after a second downward step differs from a broad,
    # still-positive shoulder after a single downward step.
    if gap >= 12 and tail < -2 and signal[outer] < .20:
        mode, estimate = 'crest_to_tail', (outer-peak)*pitch
    elif gap == 0 and tail > 2 and signal[outer] > .40:
        mode, estimate = 'mid_height', width(.45)
    else:
        return None
    if not 15 < estimate < 75:
        return None
    return mode, float(estimate), float((outer-rise)*pitch)


def profile(a, pitch):
    if a.shape!=(768,1024) or a.dtype!=np.uint16 or not .5<pitch<1.2:
        raise ValueError('Expected one native Q9 image')
    a=a.astype(float)
    b=gaussian_filter(a,2)
    lo,hi=np.percentile(b,[10,95])
    centers=list(read9.taper._tops(b,lo+.4*(hi-lo)))
    if len(centers)!=1:
        return
    y,x,r=centers[0]
    limit=int(min(x,y,1024-x,768-y))
    if (limit-r)*pitch<65:
        return
    rows=read9.taper._profiles(a,y,x,limit)
    return np.median(rows,axis=0)/257,pitch,r


def acquire(folder):
    folder=folder.resolve()
    seen,sites=set(),{}
    with (folder/'trace.jsonl').open() as f:
        for line in f:
            if '"proposal"' in line:
                break
            if '"image"' not in line:
                continue
            row=json.loads(line)
            if row['mag']<100000 or row['det'] not in SETTINGS:
                continue
            path=(folder/row['image']).resolve()
            meta=path.with_suffix('.json')
            if path.parent!=folder or path.suffix!='.png' or meta.is_symlink():
                raise ValueError('Unexpected image path')
            record=json.loads(meta.read_text())
            c,rr=record['controls'],record['readouts']
            det=c['detector']
            if (rr['charging'] or rr['touchAlarm'] or not rr['beam'] or rr['scan']['frozen']
                    or rr['scan']['frame'] in seen or det!=row['det']
                    or (c['contrast'],c['brightness'])!=SETTINGS[det]
                    or (c['hv'],c['spot'],c['dwell'])!=(1500,1,1.2e-6)
                    or any(c[k] for k in ('tilt','rot','srot','bsX','bsY'))):
                continue
            seen.add(rr['scan']['frame'])
            site=(c['stageX'],c['stageY'])
            if det in sites.setdefault(site,{}):
                continue
            optics=tuple(c[k] for k in ('mag','focus','stigX','stigY'))
            with Image.open(path) as image:
                sites[site][det]=(optics,profile(np.asarray(image),rr['pixel']*1e9))
    pairs={}
    for site,views in sites.items():
        if len(views)!=2 or any(math.dist(site,v)<2.5e-7 for v in pairs):
            continue
        (a,x),(b,y)=views.values()
        if a==b and x is not None and y is not None:
            pairs[site]=(x,y)
    return list(pairs.values())


def combine(pairs):
    rows=[]
    for a,b in pairs:
        if a and b and a[0]==b[0] and max(a[1],b[1])/min(a[1],b[1]) < 1.12:
            rows.append((a[0],median([a[1],b[1]]),median([a[2],b[2]])))
    out=dict(submit=False,pairs=len(rows),mode='hold',hypothesis_rad=None,
             rise_to_tail_rad=None,requires_independent_review=True)
    if len(rows)<2 or len(set(v[0] for v in rows))>1:
        return out
    widths=[v[1] for v in rows]
    if max(widths)/min(widths)>1.15:
        return out
    angle=lambda w:round(math.atan(w/600),6)
    return dict(out,mode=rows[0][0],hypothesis_rad=angle(median(widths)),
                rise_to_tail_rad=angle(median([v[2] for v in rows])))


def evaluate(pairs, sigma_nm=2.4):
    def measure(row):
        curve,pitch,radius=row
        return classify(gaussian_filter1d(curve,sigma_nm/pitch),pitch,radius)
    return combine([(measure(a),measure(b)) for a,b in pairs])


def supported_fraction(candidate, feedback):
    """Fraction of remaining angular interval length covered, never a probability.

    At least one accepted answer is required for a bounded interval. Closed
    endpoints carry no length; blind_audit.classify handles endpoint verdicts.
    """
    if candidate is None or not any(x['accepted'] for x in feedback):
        return None
    intervals=[(x['answer_SI']['value']/1.1, x['answer_SI']['value']/.9,x['accepted'])
               for x in feedback if x['accepted'] or x['feedback']=='value out of tolerance']
    low,high=candidate/1.1,candidate/.9
    breaks=sorted({low,high}|{v for a,b,_ in intervals for v in (a,b)})
    whole=covered=0.
    for x,y in zip(breaks,breaks[1:]):
        t=(x+y)/2
        if all((a<=t<=b)==ok for a,b,ok in intervals):
            whole+=y-x
            if low<=t<=high:
                covered+=y-x
    return round(covered/whole,4) if whole>0 else None


def audit(root):
    reports=[]
    for r in range(8,30):
        folder=root/f'q9r{r}'
        pairs=acquire(folder)
        baseline=evaluate(pairs)
        alternatives=[evaluate(pairs,s) for s in (2.,2.8)]
        # Feedback is used only after all image measurements have completed.
        traces=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
        feedback=[dict(answer_SI=x['SI'],accepted=y['correct'],feedback=y['reason'])
                  for x,y in zip(traces,traces[1:]) if 'proposal' in x]
        verdict=lambda key:blind_audit.classify(baseline[key],feedback)[0]
        reports.append(dict(run=r,route=baseline['mode'],pairs=baseline['pairs'],
                            alternate=verdict('hypothesis_rad'),rise=verdict('rise_to_tail_rad'),
                            interval_length_fraction={k:supported_fraction(baseline[v],feedback)
                                for k,v in [('rise','rise_to_tail_rad'),('alternate','hypothesis_rad')]},
                            same_route_at_both_scales=all(x['mode']==baseline['mode'] for x in alternatives)))
    return dict(scope='Q9 R8–29 development. Four narrow cases informed routing and width selection. '
                      'Two smoothing changes test profile sensitivity only. Indeterminate outcomes are not passes. '
                      'Only first pre-answer top-down detector pairs per site are used. '
                      'Fractions describe covered angular interval length, not pass probabilities. '
                      'No fraction without a bounded interval and a candidate.',
                modes=Counter(row['route'] for row in reports),
                outcomes={k:Counter(row[k] for row in reports) for k in ('rise','alternate')},
                cases=reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    result=audit(args.folder) if args.audit else evaluate(acquire(args.folder))
    print(json.dumps(result,allow_nan=False,indent=2))
