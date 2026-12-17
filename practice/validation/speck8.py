"""Q8 R6–13 development diagnostic for an isolated, one-pixel survey peak.

Run python -B practice/validation/speck8.py from the project directory.
Only proposes a NEW view after the primary Q8 planner holds at 562x.
A detector glitch can give the same signal. Two high-magnification views
are still required. The smoothed check is correlated with the raw peak.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

if __package__:
    from . import quick8
else:
    import quick8

RULE = dict(min_z=8., min_smoothed=24., min_ratio=1.3, sigma_px=.6)
BATCH = tuple(range(6,14))


def candidates(a, idx):
    """Return local maxima within repeated comb gaps, in image coordinates."""
    if a.shape != (768,1024) or a.dtype!=np.uint16:
        raise ValueError('native 16-bit survey required')
    a=a.astype(float)/256
    sm=nd.gaussian_filter(a,1.)
    lo,hi=np.percentile(sm,[14,86],axis=0)
    bright=sm>(lo+hi)/2
    columns=(hi-lo>32)&(np.count_nonzero(bright[1:]!=bright[:-1],axis=0)>=18)
    parts=nd.find_objects(nd.label(nd.binary_closing(columns,iterations=3))[0])
    slices=[s for s, in parts if s.stop-s.start>=100]
    if len(slices)!=1:
        raise ValueError('ambiguous comb width')
    sl=slices[0]
    strip=a[:,sl]
    profile=np.median(strip,axis=1)
    low,high=np.percentile(profile,[10,90])
    if high-low<20:
        raise ValueError('weak comb contrast')
    dark=profile<(low+high)*.5
    amplitude=np.median(strip[~dark],0)-np.median(strip[dark],0)
    if np.median(amplitude)<20:
        raise ValueError('weak tooth pattern')
    supported=nd.gaussian_filter1d(amplitude,2.)>.82*np.median(amplitude)
    supported=nd.binary_erosion(supported,iterations=5)
    if supported.sum()<100:
        raise ValueError('insufficient repeated teeth')
    gates=np.zeros_like(dark)
    for (s,) in nd.find_objects(nd.label(dark)[0]):
        width=s.stop-s.start
        if s.start==0 or s.stop==len(dark) or not 4<=width<=36:
            continue
        gates[s.start+width//4:s.stop-width//4]=True
    if nd.label(gates)[1]<4:
        raise ValueError('insufficient resolved gaps')
    residual=strip-profile[:,None]
    sigma=1.4826*np.median(np.abs(residual),axis=1)
    z=residual/np.maximum(sigma[:,None],1.)
    smooth=nd.gaussian_filter(residual,RULE['sigma_px'])
    y,x=np.where((z==nd.maximum_filter(z,5)) & supported[None,:] & gates[:,None])
    return sorted([(float(z[j,i]),float(smooth[j,i]),idx,int(i+sl.start),int(j))
                   for j,i in zip(y,x)], reverse=True)[:2]


def select(hits):
    """Rank both sides together. Reject multiple strong peaks even if unequal."""
    peaks=sorted(hits,reverse=True)
    if len(peaks)<2 or peaks[0][0]<RULE['min_z'] or peaks[0][1]<RULE['min_smoothed']:
        return dict(action='hold',submit=False,reason='weak')
    z,height,frame,x,y=peaks[0]
    if peaks[1][0]>=RULE['min_z'] or z<RULE['min_ratio']*peaks[1][0]:
        return dict(action='hold',submit=False,reason='ambiguous')
    return dict(action='reimage',submit=False,frame=frame,pixel=[x,y],
                z=round(z,2),smoothed=round(height,2),runner_up_z=round(peaks[1][0],2))


def check_pair(images):
    try:
        return select(candidates(images[10],10)+candidates(images[11],11))
    except (ValueError,KeyError,TypeError,AttributeError):
        return dict(action='hold',submit=False,reason='quality')


def propose(rows,images):
    """Pass a single verified frame prefix and native surveys indexed by 10,11."""
    if (len(rows)!=12 or [t.get('frame') for t in rows]!=list(range(12))
            or any(t.get('n')!=8 or t.get('r')!=rows[0].get('r') for t in rows)
            or any(t.get('mag')!=562 or t.get('det')!='bse' or t.get('tilt')!=0
                   for t in rows[10:]) or set(images)!={10,11}):
        return dict(action='hold',submit=False,reason='prefix')
    try:
        base=quick8.plan(None,rows,reader=images.__getitem__)
    except (ValueError,KeyError,TypeError,AttributeError):
        return dict(action='hold',submit=False,reason='primary_error')
    if 'hold' not in base:
        return dict(action='defer_to_primary',submit=False)
    return check_pair(images)


def erase(images,out):
    """Diagnostic null. Replace the candidate with local row medians."""
    i=out['frame']
    x,y=out['pixel']
    masked=images[i].copy()
    y0,y1=max(0,y-5),min(len(masked),y+6)
    a=masked[y0:y1,max(0,x-30):x+31]
    masked[y0:y1,max(0,x-5):x+6]=np.median(a,axis=1)[:,None]
    return {**images,i:masked}


def evaluate(path):
    results=[]
    for r in BATCH:
        folder=path/f'q8r{r}'
        rows=[]
        with (folder/'trace.jsonl').open() as f:
            for line in f:
                item=json.loads(line)
                if 'image' in item:
                    rows.append(item)
                if len(rows)==12:
                    break
        if len(rows)!=12 or any(t['r']!=r for t in rows):
            raise ValueError('incomplete survey')
        images={}
        for i in (10,11):
            src=folder/rows[i]['image']
            if src.resolve().parent!=folder.resolve() or src.suffix!='.png':
                raise ValueError('unexpected image file')
            with Image.open(src) as im:
                images[i]=np.asarray(im)
        main=propose(rows,images)
        diag=check_pair(images)
        erased=None
        if diag['action']=='reimage':
            erased=check_pair(erase(images,diag))['action']
        results.append(dict(run=r,route=main['action'],diagnostic=diag['action'],
                            z=diag.get('z'),smoothed=diag.get('smoothed'),
                            runner_up_z=diag.get('runner_up_z'),masked_control=erased))
    return dict(scope='Development data only. R12 and R13 informed thresholds. '
                'Masked controls erase the predicted spot, not a known truth. '
                'Diagnostic also run on primary successes for analysis only. '
                'No answers, feedback, downstream images or live scoring used.',
                rule=RULE,runs=results)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    print(json.dumps(evaluate(root/'local/series/all'),indent=2,allow_nan=False))
