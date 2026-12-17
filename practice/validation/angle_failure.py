"""Development-only test for a weak outer transition missed by read9.

Usage: python practice/validation/angle_failure.py --case DIR --history DIR ...
Each folder contains an archived Q9 practice sequence. Only pre-answer native
frames and control/readout metadata are read into the measurement. No scoring
operation. A dark annulus is a cue for a second hypothesis, not proof of a foot.
"""
import argparse
from collections import defaultdict
import json
from math import atan
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

if __package__:
    from . import read9
else:
    import read9


def transitions(a, pitch):
    """Compare the strongest fall to the last fall followed by a dark trough.

    Empirical thresholds apply only at this contrast and detector gain. Pitch
    is nm per pixel. All slopes use 8-bit-equivalent counts per nm.
    """
    if a.shape != (768, 1024) or a.dtype != np.uint16 or not .5 < pitch < 1.2:
        raise ValueError('Unexpected native scan or resolution')
    a = a.astype(float)
    smooth = gaussian_filter(a, 2.)
    l,h = np.percentile(smooth, [10,95])
    centers = list(read9.taper._tops(smooth, l+.4*(h-l)))
    if len(centers)!=1:
        return
    y,x,radius=centers[0]
    limit=int(min(x,y,1024-x,768-y))
    if limit < radius+30:
        return
    rays=read9.taper._profiles(a,y,x,limit)
    curve=gaussian_filter1d(np.median(rays,0),2.4/pitch)/257
    bg=np.median(curve[:int(.65*radius)])
    g=np.gradient(curve)/pitch
    top=int(np.argmax(g[:int(radius*1.4)]))
    if not .7*radius < top < 1.4*radius:
        return
    peaks=find_peaks(-g,height=.7,prominence=.2,distance=int(7/pitch))[0]
    peaks=[j for j in peaks if j>top+5/pitch]
    if not peaks:
        return
    strong=max(peaks,key=lambda j:-g[j])
    outer=peaks[-1]
    post=curve[outer+int(5/pitch):outer+int(20/pitch)]
    if len(post)<int(12/pitch):
        return
    gap=(outer-strong)*pitch
    ratio=g[outer]/g[strong]
    trough=float(bg-np.median(post))
    contact=read9.measure(a,pitch/1000)['contact']
    return dict(separated=bool(gap>=12 and ratio<.65 and trough>=2),
                top_nm=top*pitch, strong_nm=strong*pitch, outer_nm=outer*pitch,
                separation_nm=gap, outer_slope_ratio=ratio, trough_depth=trough,
                outer_angle=atan((outer-top)*pitch/600),
                contact_at_strong=None if contact is None else
                bool(abs(np.tan(contact)*600-(strong-top)*pitch)<6))


def analyze(folder):
    frames=[]
    sites=defaultdict(dict)
    folder=folder.resolve()
    seen=set()
    with (folder/'trace.jsonl').open() as f:
        for line in f:
            if '"proposal"' in line:
                break
            if '"image"' not in line:
                continue
            row=json.loads(line)
            if row['mag']<100000 or row['det'] not in read9.DETS:
                continue
            path=(folder/row['image']).resolve()
            if path.parent!=folder or path.suffix!='.png':
                raise ValueError('Unexpected path')
            state=json.loads(path.with_suffix('.json').read_text())
            rr,c=state['readouts'],state['controls']
            if (rr['charging'] or not rr['beam'] or rr['touchAlarm'] or rr['scan']['frozen']
                    or c['detector']!=row['det'] or rr['scan']['frame'] in seen
                    or any(c[k] for k in ('tilt','rot','srot','bsX','bsY'))):
                raise ValueError('Unsupported scan')
            seen.add(rr['scan']['frame'])
            with Image.open(path) as im:
                result=transitions(np.asarray(im),rr['pixel']*1e9)
            optics=tuple(c[k] for k in ('mag','focus','hv','spot','stigX','stigY'))
            sites[c['stageX'],c['stageY']][c['detector']]=(optics,result)
            frames.append(result)
    pairs=[]
    for views in sites.values():
        if not all(k in views for k in read9.DETS):
            continue
        (o,a),(p,b)=(views[k] for k in read9.DETS)
        if o==p and a and b:
            pairs.append((a,b))
    repeated=sum(a['separated'] and b['separated'] for a,b in pairs)
    return dict(acquired=len(frames), detected=len([r for r in frames if r]),
                latest_paired_sites=len(pairs), paired_weak_outer_sites=repeated,
                flag=repeated>=2), [r for r in frames if r]


def summarize(case, history):
    out,rows=analyze(case)
    if not rows:
        raise ValueError('No usable profiles')
    history=list(history)
    if len({d.resolve() for d in [case,*history]})!=1+len(history):
        raise ValueError('Repeated specimen folder')
    hist=[analyze(folder)[0] for folder in history]
    spans={}
    for k in ('top_nm','strong_nm','outer_nm','separation_nm','outer_slope_ratio',
              'trough_depth','outer_angle'):
        values=[float(v[k]) for v in rows]
        spans[k]=[round(f(values),5) for f in (min,median,max)]
    out.update(weak_outer_views=sum(v['separated'] for v in rows),
               contact_available=sum(v['contact_at_strong'] is not None for v in rows),
               contact_within_6nm_of_strong=sum(v['contact_at_strong'] is True for v in rows),
               min_median_max=spans)
    return dict(scope='Q9 retrospective, same-stage paired scans only for flag. View ranges include repeat focus settings.',
                case=out,
                comparison=dict(specimens=len(hist),flagged=sum(x['flag'] for x in hist),
                                paired_sites=sum(x['latest_paired_sites'] for x in hist),
                                weak_outer_paired_sites=sum(x['paired_weak_outer_sites'] for x in hist)),
                interpretation=[
                    'A second, weaker falling edge can lie outside the dominant fall in the wall profile.',
                    'The outer_angle range is a geometric hypothesis in radians using 600 nm height. It is neither a verified answer nor a confidence interval.',
                    'Charging flags were excluded. Edge contrast, detector response and halo formation can still confound both detectors. Independent geometry is needed.',
                    'Post-hoc thresholds developed on the failure. Historical specificity does not establish predictive performance. No trial labels or submitted values enter the calculation.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--history',type=Path,nargs='+',required=True)
    args=p.parse_args()
    print(json.dumps(summarize(args.case,args.history),indent=2,allow_nan=False))
