"""Offline Q9 check for a tilt about the x axis, with the pillar top moving up.

Usage: python -B practice/validation/tilt9.py local/series/all/q9r22

Only matching detector pairs of native scans before the first answer are used.
Missing images or ambiguous geometry yield holds. All measurements are local
hypotheses for inspection. No submission and no claim of a true boundary.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import find_peaks

if __package__:
    from . import read9
else:
    import read9

HEIGHT = 600.0  # nm


def offsets(degrees, z_um=82.0):
    """Planar stage displacement, pillar parallax, vertical foreshortening."""
    if not (10 <= degrees <= 30 and 81 <= z_um <= 83):
        raise ValueError('unsupported tilt or specimen calibration')
    t = math.radians(degrees)
    return z_um * math.tan(t), HEIGHT * math.sin(t), math.cos(t)


def _peak(p, i):
    if not 0 < i < len(p)-1:
        return float(i)
    a, b, c = p[i-1:i+2]
    return float(i + .5*(a-c)/(a+c-2*b)) if b > max(a,c) else float(i)


def flat_top(a, pitch):
    """Fit radii from the first rise in all sectors of the untilted pillar."""
    b = nd.gaussian_filter(a.astype(float), 2)
    lo,hi = np.percentile(b,[10,95])
    centers = list(read9.taper._tops(b, lo+.4*(hi-lo)))
    if len(centers) != 1:
        return
    y,x,r = centers[0]
    limit = int(min(y,x,768-y,1024-x))
    if not (45 < r*pitch < 240 and limit > r+30/pitch):
        return
    rays = read9.taper._profiles(a.astype(float),y,x,limit)
    g = nd.gaussian_filter1d(rays, 2.5/pitch, order=1)
    start,stop = int(.8*r),min(limit,int(1.2*r))
    ri = np.array([_peak(t,start+np.argmax(t[start:stop])) for t in g])
    if np.percentile(abs(ri-np.median(ri)),90) * pitch > 6:
        return
    return float(x),float(y),float(np.median(ri))*pitch


def _ring(b, x, y, p, c, expected):
    """Look for a single approximately concentric annulus at the base.

    Half-intensity contours are brightness marks only. A first harmonic in
    deprojected radial distances estimates small centre displacements. This
    is a veto on interpretation, never a measure of physical radii.
    """
    phi = np.arange(48)*np.pi/24
    theta = phi[:,None] + np.arange(-3,4)[None,:]*np.pi/168
    limit = int(min(300, p*x, p*(1023-x), p*y/c, p*(767-y)/c))
    if limit < 250:
        return
    r = np.arange(limit)
    vals = nd.map_coordinates(b.astype(float),
        [y+np.cos(theta[:,:,None])*r*c/p, x+np.sin(theta[:,:,None])*r/p],
        order=1)
    profiles = nd.gaussian_filter1d(vals.mean(axis=1),5,axis=1)
    core = np.median(profiles[:,:40],axis=1)
    peak = profiles.max(axis=1)
    mask = profiles > ((peak+core)/2)[:,None]
    inner = np.argmax(mask,axis=1)
    outer = limit-1-np.argmax(mask[:,::-1],axis=1)
    valid = ((inner>40) & (outer<limit-5) & (outer-inner>8)
             & (peak-core > np.maximum(80,4*profiles[:,:40].std(axis=1))))
    if valid.sum()<40:
        return
    design = np.column_stack([np.ones(48),np.sin(phi),np.cos(phi)])[valid]
    radii = np.column_stack([inner,outer])[valid]
    marks = np.linalg.lstsq(design,radii,rcond=None)[0]
    spread = np.percentile(abs(design @ marks-radii),90)
    shift = float(c*(marks[2,1]-marks[2,0]))
    if (spread>14 or np.max(np.abs(marks[1:]))>30 or abs(shift)>.35*expected):
        return
    return dict(sectors=int(valid.sum()),half_height_nm=np.round(marks[0],1).tolist(),
                apparent_y_difference_nm=round(shift,2),residual90_nm=round(float(spread),2))


def pair(a, b, flat_nm, tilted_nm, degrees, dy_um, z_um=82.0):
    """Match the projected front rim, then locate a separate base transition.

    With projected y positive downwards, front points satisfy
    y_top(x)=cy+cos(t)*sqrt(Rt^2-x^2) and
    y_foot(x)=cy+H*sin(t)+cos(t)*sqrt(Rb^2-x^2).
    Vertically differencing registered top and foot cancels cy. Independent
    sub-arcs expose unstable marks. Face texture or halo can still bias both.
    """
    shift, parallax, c = offsets(degrees,z_um)
    out = dict(submit=False, status='hold', expected_parallax_nm=round(parallax,2))
    def hold(msg):
        return dict(out,reason=msg)
    if any(im.shape!=(768,1024) or im.dtype!=np.uint16 for im in (a,b)):
        return hold('native 16-bit images required')
    if not (.4<flat_nm<1.5 and .5<tilted_nm<3.5 and abs(dy_um-shift)<.24):
        return hold('pitch or stage compensation outside supported bounds')
    top=flat_top(a,flat_nm)
    if not top:
        return hold('unresolved top at zero tilt')
    x,y,r=top
    out['top_nm']=round(r,2)
    p=tilted_nm
    x0 = 511.5+(x-511.5)*flat_nm/p
    y0 = 383.5+((y-383.5)*flat_nm*c+(dy_um-shift)*1000*c-parallax)/p
    if not (x0-r/p>0 and x0+r/p<1023 and y0-r*c/p>0):
        return hold('projected top outside field')
    ring = _ring(b,x0,y0+parallax/p,p,c,parallax)
    if ring:
        out['brightness_ring']=ring
        return hold('nearly concentric brightness contours, no independent parallax evidence')
    # Broad sector split into seven equal strips. Sample y in nm units.
    dx = np.linspace(-.8*r,.8*r,105)
    xx = x0+dx/p
    u = np.sqrt(r*r-dx*dx)
    yfront = y0+c*u/p
    depth = np.arange(-180.,181.+parallax+220.)
    yy = yfront[None,:]+depth[:,None]/p
    profile = nd.map_coordinates(b.astype(float),[yy,np.broadcast_to(xx,yy.shape)],
                                  order=1,mode='nearest')
    g=nd.gaussian_filter1d(profile,3.2,order=1,axis=0)
    rising = np.median(g,axis=1)
    j = int(np.argmax(rising[:361]))
    floor = np.percentile(abs(rising[:361]),55)
    if j<10 or j>350 or rising[j] <= 5*max(1.,floor):
        return hold('no isolated projected top rise')
    top_shift = _peak(rising,j)-180
    out['registration_nm'] = round(top_shift,2)
    if abs(top_shift)>155 or min(yy[j])<20 or y0+(top_shift-r*c)/p<5:
        return hold('unreliable registration')
    # A lower edge at small tilt can be masked by the next pillar. Do not
    # assume the strongest brightness transition identifies the true foot.
    groups = np.median(g.reshape(len(depth),7,-1),axis=2)
    widths,competing,tops=[],0,[]
    for i,col in enumerate(groups.T):
        rise = j-10+int(np.argmax(col[j-10:j+11]))
        if col[rise] < .25*rising[j] or abs(rise-j)>7:
            continue
        t=_peak(col,rise)
        tops.append(t)
        sector=slice(i*15,(i+1)*15)
        xoff=float(np.median(dx[sector]))
        start=int(t+parallax+8*c)
        stop=min(int(t+parallax+195*c),len(col)-1)
        floor=np.median(abs(col[:max(10,j-15)]))
        threshold=max(.055*rising[j],5*floor)
        peaks=find_peaks(-col[start:stop],distance=11,height=threshold,
                         prominence=.75*threshold)[0]+start
        peaks=[k for k in peaks if max(yy[k,sector])<755]
        if not peaks:
            continue
        k=min(peaks,key=lambda v:col[v])
        competing+=int(any(q!=k and col[q]<.35*col[k] for q in peaks))
        d=(_peak(-col,k)-t-parallax)/c
        base=math.hypot(math.sqrt(r*r-xoff*xoff)+d,xoff)
        widths.append(base-r)
    out.update(strips=len(widths),ambiguous_strips=competing)
    if len(widths)<6 or np.ptp(tops)>9:
        return hold('incomplete or inconsistent tilted edges')
    w=float(np.median(widths))
    span=float(np.percentile(abs(np.asarray(widths)-w),85))
    out.update(width_nm=round(w,2),spread_nm=round(span,2))
    if competing>=2 or not 12<w<180 or max(span,1.5*p)>.09*w:
        return hold('edge ambiguity or excessive width dispersion')
    out.update(status='review',hypothesis_rad=round(math.atan(w/HEIGHT),6))
    return out


def _state(folder,row):
    path=(folder/row['image']).resolve()
    if path.parent != folder or path.suffix!='.png':
        raise ValueError('unexpected path')
    side=path.with_suffix('.json').resolve()
    if side.parent!=folder:
        raise ValueError('unexpected sidecar')
    state=json.loads(side.read_text())
    c,rr=state['controls'],state['readouts']
    if (rr['charging'] or rr['touchAlarm'] or not rr['beam'] or rr['scan']['frozen']
        or c['detector']!=row['det'] or c['mag']!=row['mag']
        or abs(math.degrees(c['tilt'])-row['tilt'])>.01
        or any(c[k] for k in ('rot','srot','bsX','bsY'))
        or any(abs(rr['stage'][k]-c[key])>1e-10
               for k,key in [('x','stageX'),('y','stageY'),('tilt','tilt'),('rot','rot')])):
        return
    return path,c,rr


def inspect(directory,z_um=82.):
    folder=directory.resolve()
    flats,rows,seen=[],[],set()
    for line in (folder/'trace.jsonl').read_text().splitlines():
        item=json.loads(line)
        if 'proposal' in item:
            break
        if ('image' not in item or item['mag']<38000 or
                item['det'] not in ('inlens','etd') or item.get('n')!=9):
            continue
        state=_state(folder,item)
        if not state:
            continue
        path,c,rr=state
        seq=rr['scan']['frame']
        if seq in seen:
            continue
        seen.add(seq)
        if c['tilt']==0 and c['mag']>=100000:
            flats.append((item['frame'],path,c,rr))
            continue
        angle=math.degrees(c['tilt'])
        if not 10<=angle<=30:
            continue
        shift=offsets(angle,z_um)[0]
        match=next(((n,f,control,read) for n,f,control,read in reversed(flats)
                  if all(c[k]==control[k] for k in ('detector','hv','spot','wd','stigX','stigY'))
                  and abs(c['stageX']-control['stageX'])<1e-10
                  and abs((c['stageY']-control['stageY'])*1e6-shift)<.24
                  and read['scan']['frame']<seq),None)
        if not match:
            rows.append(dict(tilted=item['frame'],status='hold',reason='missing aligned flat view'))
            continue
        n,f,control,read=match
        with Image.open(f) as a, Image.open(path) as b:
            result=pair(np.asarray(a),np.asarray(b),read['pixel']*1e9,rr['pixel']*1e9,
                        angle,(c['stageY']-control['stageY'])*1e6,z_um)
        rows.append(dict(flat=n,tilted=item['frame'],detector=c['detector'],**result))
    return dict(submit=False,views=rows,note='Review only. Verify same pillar and edge identity independently.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--z-um',type=float,default=82.)
    args=parser.parse_args()
    print(json.dumps(inspect(args.directory,args.z_um),allow_nan=False,indent=2))
