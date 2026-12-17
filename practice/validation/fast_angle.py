"""Q9 native F12–17 only. Three fixed pairs, one decode and profile per image.

OPENBLAS_NUM_THREADS=1 python -B practice/validation/fast_angle.py local/series/all

The independent reference uses the four original readers on six-frame copies.
Any field mismatch invalidates the benchmark. No answers or scoring calls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import find_peaks

if __package__:
    from . import angle_failure, angle_vote, guarded9, narrow9, profile9, prospective9, read9
else:
    import angle_failure, angle_vote, guarded9, narrow9, profile9, prospective9, read9


def _require(ok):
    if not ok:
        raise ValueError('Need six ordered, complete, fresh Q9 top-down frames')


def _inputs(folder, run):
    """Stop before any supplementary images. Limit input to one known scan protocol."""
    folder = folder.resolve()
    _require(not (folder/'trace.jsonl').is_symlink())
    samples, sites, last = [], [], -1
    with (folder/'trace.jsonl').open() as src:
        for line in src:
            _require('"proposal"' not in line and '"correct"' not in line)
            if '"image"' not in line:
                continue
            row = json.loads(line)
            if row['frame'] < 12:
                continue
            i = len(samples)
            det = read9.DETS[i % 2]
            mag = (128000,145000,135000)[i//2]
            _require((row['n'],row['r'],row['frame'],row['det'],row['mag'],row['tilt'])
                     == (9,run,12+i,det,mag,0))
            path = folder / row['image']
            side = path.with_suffix('.json')
            _require(path.parent == folder and path.suffix == '.png' and not path.is_symlink()
                     and not side.is_symlink() and path.is_file())
            state = json.loads(side.read_text())
            c, rr = state['controls'], state['readouts']
            pitch = rr['pixel']
            _require(rr['beam'] and not (rr['charging'] or rr['touchAlarm'] or rr['scan']['frozen'])
                     and rr['scan']['frame'] > last and .5 < pitch*1e9 < 1.2
                     and pitch*1e6 == pitch*1e9/1000 and c['mag'] == rr['mag'] == mag
                     and c['detector'] == det and c['res'] == '1024x768'
                     and (c['contrast'],c['brightness']) == profile9.SETTINGS[det]
                     and (c['hv'],c['spot'],c['dwell']) == (1500,1,1.2e-6)
                     and all(c[k] == 0 for k in ('tilt','rot','srot','bsX','bsY')))
            last = rr['scan']['frame']
            pos = (c['stageX'],c['stageY'])
            optics = tuple(c[k] for k in ('focus','stigX','stigY','wd'))
            if i%2 == 0:
                _require(all(math.dist(pos,v) >= 2.5e-7 for v in sites))
                sites.append(pos)
                first = (pos,optics,pitch)
            else:
                _require((pos,optics,pitch) == first)
            samples.append((path,pitch,row))
            if len(samples) == 6:
                return samples
    raise ValueError('Incomplete Q9 acquisition')


def _marks(rays, radius, spread, pitch, info):
    """Same sector functions, support and MAD checks as read9.measure."""
    sigma = max(1.,.003/pitch)
    marks = {}
    for method, mark in (
        ('ridges', lambda p: read9.ridge_pair._pair(p,radius,spread)),
        ('falloff', lambda p: read9.rim_falloff._sector(p,radius,spread,sigma)),
        ('contact', lambda p: read9.contact(p,pitch,radius))):
        pairs = [v for p in rays if (v:=mark(p)) is not None]
        info['n_'+method] = len(pairs)
        if len(pairs) < 12:
            continue
        u,v = np.array(pairs).T
        w = v-u
        width = float(np.median(w))
        mad = float(np.median(abs(w-width)))
        if method == 'ridges':
            if any(np.percentile(abs(t-np.median(t)),75) > .1*np.median(t) for t in (u,v,w)):
                continue
        elif width <= 3*sigma or mad > .1*width:
            continue
        marks[method] = dict(top_nm=round(float(np.median(u))*pitch*1000,2),
                             base_nm=round(float(np.median(v))*pitch*1000,2),
                             width_nm=round(width*pitch*1000,2), mad_nm=round(mad*pitch*1000,2))
        info[method] = math.atan(width*pitch/read9.taper.HEIGHT_UM)
    info['marks'] = marks


def _area(curve, p, radius):
    rise = np.argmax(np.gradient(curve)[:int(1.3*radius)])
    bg = np.median(curve[:int(.65*rise)]) if rise > 10 else 0.
    profile = curve-bg
    amp = profile.max()
    if not (.7*radius < rise < 1.4*radius and 30 < amp < 150 and 62 < bg < 84):
        return None
    start = int(np.argmax(profile>.10*amp))
    stop = len(profile)-int(np.argmax(profile[::-1]>.12*amp))
    if start < 6 or stop+5 >= len(profile) or (stop-start)*p > 200:
        return None
    return float(profile[start-6:stop].sum()*p)


def _transition(curve,p,radius,contact):
    g = np.gradient(curve)/p
    top = int(np.argmax(g[:int(radius*1.4)]))
    if not .7*radius < top < 1.4*radius:
        return None
    peaks = find_peaks(-g,height=.7,prominence=.2,distance=int(7/p))[0]
    peaks = [j for j in peaks if j>top+5/p]
    if not peaks:
        return None
    strong, outer = max(peaks,key=lambda j:-g[j]), peaks[-1]
    post = curve[outer+int(5/p):outer+int(20/p)]
    if len(post)<int(12/p):
        return None
    gap, ratio = (outer-strong)*p, g[outer]/g[strong]
    trough = float(np.median(curve[:int(.65*radius)])-np.median(post))
    return dict(separated=bool(gap>=12 and ratio<.65 and trough>=2),
                top_nm=top*p,strong_nm=strong*p,outer_nm=outer*p,
                separation_nm=gap,outer_slope_ratio=ratio,trough_depth=trough,
                outer_angle=math.atan((outer-top)*p/600),
                contact_at_strong=None if contact is None else
                bool(abs(np.tan(contact)*600-(strong-top)*p)<6))


def _frame(sample):
    path,pixel,t = sample
    with Image.open(path,formats=['PNG']) as im:
        _require(im.size == (1024,768))
        a = np.asarray(im)
        _require(a.dtype == np.uint16 and a.ndim == 2)
    pitch,p = pixel*1e6,pixel*1e9
    a = a.astype(float)
    b = nd.gaussian_filter(a,2.)
    lo,hi = np.percentile(b,[10,95])
    centers = list(read9.taper._tops(b,lo+.4*(hi-lo)))
    data = dict(frame=t['frame'],site=(t['frame']-12)//2+1,
                detector=t['det'],mag=t['mag'],pitch_nm=pitch*1000,
                n_ridges=0,n_falloff=0,n_contact=0,**dict.fromkeys(read9.METHODS))
    if len(centers)!=1:
        return dict(data,issue='one complete top required'),None,None,None
    y,x,r = centers[0]
    data['center_px'] = [round(float(x),1),round(float(y),1)]
    limit = int(min(y,x,768-y,1024-x))
    if limit <= r+15:
        return dict(data,issue='recenter pillar'),None,None,None
    rays = read9.taper._profiles(a,y,x,limit)
    _marks(rays,r,hi-lo,pitch,data)
    raw = np.median(rays,axis=0)
    curve = nd.gaussian_filter1d(raw,2.4/p)/257
    area = _area(curve,p,r) if (limit-r)*p >= 55 else None
    edge = _transition(curve,p,r,data['contact']) if limit >= r+30 else None
    narrow = (raw/257,p,r) if (limit-r)*p >= 65 else None
    return data,area,edge,narrow


def _report(frames):
    """read9.inspect aggregation restricted to three complete matched sites."""
    stats, estimates, problems = {}, [], []
    for m in read9.METHODS:
        vals = {d:{t['site']:t[m] for t in frames if t['detector']==d and t[m] is not None}
                for d in read9.DETS}
        a,b = vals.values()
        shared = sorted(a.keys() & b.keys())
        gap = max((max(a[s],b[s])/min(a[s],b[s])-1 for s in shared),default=None)
        stats[m] = dict(paired_sites=shared,max_pair_gap=gap)
        for d,group in vals.items():
            v = list(group.values())
            stats[m][d] = [len(v),median(v) if v else None]
            if len(v) >= 2:
                center = median(v)
                estimates.append(center)
                if max(abs(x/center-1) for x in v)>.10:
                    problems.append(f'{d} {m} varies by site')
        if gap is not None and gap>.10:
            problems.append(f'{m} detector gap >10%')
    if len(stats['contact']['paired_sites'])<2:
        problems.append('recenter or refocus to locate both transitions')
    if not any(len(stats[m]['paired_sites'])>=2 for m in ('ridges','falloff')):
        problems.append('need another edge definition on paired sites')
    summary = dict(frames=frames,excluded=[],paired_sites=[1,2,3],summary=stats,
                   sensitivity=None,review_rad=None,reasons=problems)
    if estimates:
        lo,hi = min(estimates),max(estimates)
        center,mismatch = 2*lo*hi/(lo+hi),(hi-lo)/(hi+lo)
        summary['sensitivity'] = dict(low=lo,high=hi,center=center,worst=mismatch)
        if mismatch>.10:
            problems.append('no shared 10% support across definitions')
        if not problems:
            summary['review_rad'] = center
    return summary


def _finish(report,areas,transitions,narrow):
    primary = prospective9.recommend(report)
    area = profile9.estimate(areas)
    flags, edges = transitions
    def rounded(v):
        return round(v,5) if v else None
    def middle(key):
        return rounded(median(t[key] for t in edges)) if edges else None
    metrics = dict(locked=primary['value'], advisory=primary['guard']['advisory'],
                   contact=rounded(primary['contact']), falloff=rounded(primary['falloff']),
                   area=area['estimate_rad'],area_review=area['review'],
                   outer=middle('outer_angle'),n_outer=sum(t['separated'] for t in edges),
                   n_edges=len(edges),outer_nm=middle('outer_nm'),inner_nm=middle('top_nm'))
    return dict(submit=False,report=report,primary=primary,areas=areas,area=area,flags=flags,
                transitions=edges,narrow=narrow,metrics=metrics,guard=guarded9.review(metrics),
                vote=angle_vote.recommend(metrics))


def inspect(root,run,pool):
    """Pool maps preserve frame order. No cached data outlive a call."""
    try:
        _require(type(run) is int and run>0)
        folder = root.resolve()/f'q9r{run}'
        _require(not folder.is_symlink())
        frames,areas,edges,profiles = zip(*pool.map(_frame,_inputs(folder,run)))
        def paired(items):
            return [(a,b) for a,b in zip(items[::2],items[1::2]) if a is not None and b is not None]
        pairs = paired(edges)
        repeated = sum(a['separated'] and b['separated'] for a,b in pairs)
        valid = [e for e in edges if e is not None]
        stats = dict(acquired=6,detected=len(valid),latest_paired_sites=len(pairs),
                     paired_weak_outer_sites=repeated,flag=repeated>=2)
        return _finish(_report(list(frames)),[a+b for a,b in paired(areas)],
                       (stats,valid),narrow9.evaluate(paired(profiles)))
    except (ValueError,KeyError,IndexError,TypeError,AttributeError,OSError,ArithmeticError):
        return dict(submit=False,hold='check Q9 primary acquisition')


def _sequential(folder,run):
    # Execute the unmodified read9.py beside the restricted six-frame archive.
    # Time original inspection only, excluding interpreter and library startup.
    env = dict(PYTHONPATH=str(Path(read9.__file__).resolve().parents[1]),
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    cmd = ('import read9,time,json; t=time.perf_counter(); '
           'r=read9.inspect('+str(run)+'); print(json.dumps([time.perf_counter()-t,r],allow_nan=False))')
    elapsed,report = json.loads(subprocess.check_output([sys.executable,'-B','-c',cmd],
                                                        cwd=folder.parent,env=env,timeout=60))
    start = perf_counter()
    result = _finish(report,profile9.measure(folder),angle_failure.analyze(folder),
                     narrow9.evaluate(narrow9.acquire(folder)))
    return result,elapsed+perf_counter()-start


def compare(root,repeats=2,workers=4):
    if repeats<2 or repeats%2:
        raise ValueError('Use even paired repetitions')
    results = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        path = Path(tmp)
        shutil.copyfile(read9.__file__,path/'read9.py')
        for run in range(22,30):
            folder = path/f'q9r{run}'
            folder.mkdir()
            with (folder/'trace.jsonl').open('w') as trace:
                for image,_,event in _inputs(root/folder.name,run):
                    for f in (image,image.with_suffix('.json')):
                        shutil.copyfile(f,folder/f.name)
                    print(json.dumps(event),file=trace)
            times = dict(serial=[],parallel=[])
            for j in range(repeats):
                pair = {}
                for mode in (list(times) if (j+run)%2 else reversed(times)):
                    if mode=='serial':
                        item,t = _sequential(folder,run)
                    else:
                        start = perf_counter()
                        item = inspect(path,run,pool)
                        t = perf_counter()-start
                    times[mode].append(round(1000*t,2))
                    pair[mode] = json.dumps(item,sort_keys=True,allow_nan=False)
                if pair['serial']!=pair['parallel']:
                    raise ValueError(f'Field mismatch at run {run}')
            results.append(dict(run=run,all_fields_identical=True,ms=times))
    return dict(scope='Eight archived Q9 R22-29 F12-17 prefixes. Each pair alternates order. '
                      'Exact JSON equality for the complete reports, guards and comparison values. '
                      'No additional trials, submissions or official verdicts.',
                limits='Local timing includes PNG decode and per-call metadata. Excludes imports, '
                       'archive staging, acquisition, network, score and cross-process transfer.',
                repeats_per_mode=repeats,workers=workers,runs=results,
                median_of_run_medians_ms={m:round(median(median(t['ms'][m]) for t in results),2)
                                          for m in ('serial','parallel')})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.root),indent=2,allow_nan=False))
