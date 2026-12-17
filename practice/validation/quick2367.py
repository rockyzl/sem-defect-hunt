"""Read only current-run scan records, emit one offline JSON proposal."""
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import lens_square
import pad_crack
import particle_size
import wide_particle


def history(q, run):
    folder = ROOT / f'q{q}r{run}'
    trace = folder / 'trace.jsonl'
    frames = []
    if not trace.exists():
        return frames
    with trace.open() as stream:
        for line in stream:
            if '"image"' not in line or '"cmd"' not in line:
                continue
            entry = json.loads(line)
            if entry['n'] != q or entry['r'] != run or entry['frame'] != len(frames):
                raise ValueError('scan sequence mismatch')
            name = entry['image']
            if not re.fullmatch(r'scan-[a-f0-9]{32}\.png', name):
                raise ValueError('invalid scan name')
            path = folder / name
            state = json.loads(path.with_suffix('.json').read_text())
            c, r = state['controls'], state['readouts']
            stage = r['stage']
            if (r['touchAlarm'] is not False or r['beam'] is not True
                    or r['scan']['frozen'] is not False or type(r['charging']) is not bool
                    or c['res'] != '1024x768' or c['mag'] != r['mag']
                    or not 100 <= r['mag'] <= 500000
                    or not math.isclose(r['pixel']*1024*r['mag'],.127,rel_tol=.002)
                    or not all(abs(c[k]) < 1e-10 for k in ('tilt','rot','srot','bsX','bsY'))
                    or not all(abs(stage[k]) < 1e-10 for k in ('tilt','rot'))
                    or not all(abs(stage[k]) <= .0006 and abs(stage[k]-c['stage'+k.upper()])<1e-10
                               for k in ('x','y'))):
                raise ValueError('unsafe or unsupported scan geometry')
            frames.append((path,state))
    return frames


def pixels(frame):
    path,state = frame
    if state['readouts']['charging'] is not False:
        raise ValueError('charging frame excluded')
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype != np.uint16 or a.shape != (768,1024) or not np.all(a.any(axis=1)):
        raise ValueError('incomplete frame')
    return a


def mag(frame):
    return frame[1]['readouts']['mag']


def pitch(frame):
    return frame[1]['readouts']['pixel'] * 1e6


def det(frame):
    return frame[1]['controls']['detector']


def stage(frame):
    s=frame[1]['readouts']['stage']
    return [s['x']*1e6,s['y']*1e6]


def scans(reason, *items):
    return dict(scans=list(items), reason=reason)


def particle(frames):
    if len(frames)==1:
        return scans('Acquire the second survey view.',dict(y=200))
    if len(frames)==2:
        spots = []
        for frame in frames:
            spots.extend(wide_particle.isolated(pixels(frame),frame[1]))
        x,y = wide_particle.choose(spots)[0]['stage_um']
        return scans('Merge duplicate detections across two fields and select an isolated particle. Use both detectors at the same stage position.',
                     dict(x=x,y=y,mag=5000,spot=3,dwell_us=9),
                     dict(detector='etd',spot=3,mag=5300,dwell_us=4,contrast=35))
    bse = [f for f in frames[2:] if det(f)=='bse' and mag(f)>100
           and f[1]['readouts']['charging'] is False]
    if not bse:
        return dict(hold='A charge-free BSE detail image is missing.')
    b = bse[-1]
    e = frames[-1]
    if det(e)=='bse':
        return scans('Acquire a low-dose ETD view at the same stage position.',dict(detector='etd',spot=3,mag=5300,
                                               dwell_us=4,contrast=35))
    if det(e)!='etd' or math.dist(stage(b),stage(e))>.001:
        return dict(hold='The two detector views have different stage coordinates.')
    if e[1]['readouts']['charging']:
        if len(frames)==4:
            return scans('Discard the charged frame. After the warning clears, retry once at the same position with a lower dose.',
                         dict(detector='etd',spot=3,mag=5300,dwell_us=2,contrast=35))
        return dict(hold='The charging warning persisted after recapture.')
    a, et = pixels(b), pixels(e)
    check=particle_size.radial_check(a,pitch(b),et,pitch(e))
    if check['review']:
        return dict(hold='The radial edges disagree across detectors.')
    try:
        disk=particle_size.measure(et,pitch(e))
    except ValueError:
        disk=None
    if disk and not disk['review'] and abs(disk['diameter_um']/check['bse_um']-1)>.08:
        return dict(hold='The independent ETD fit deviates too far from the BSE fit.')
    return dict(value=check['mean_um'],reason='Average the charge-free BSE disk diameter and the radial ETD diameter at the same position.')


def pad(frames):
    current=frames[-1]
    if det(current)!='bse':
        return dict(hold='Pad localization requires BSE.')
    if mag(current)>440:
        hits=pad_crack.candidates(pixels(current),pitch(current))
        if len(hits)==1:
            h=hits[0]
            if (h['span_px']>=20 and h['contrast_z']>=4 and
                    all(4<u<1020 and 4<v<764 for u,v in h['tips_xy'])):
                return dict(pixel=h['image_xy'],reason='Only one complete crack is visible at high magnification. Use the midpoint along its centerline.')
        if mag(current)>1500:
            return scans('Widen the view to check the endpoints of the incomplete crack.',dict(mag=1300))
        return dict(hold='The high-magnification image does not identify a unique complete crack.')

    # The two pad columns are in the standard centered, unrotated MEMS survey.
    groups=((92,222),(92,384),(92,545),(930,340))
    if len(frames)==1:
        hits=pad_crack.candidates(pixels(current),pitch(current))
        picks=[(0,h) for h in hits] if len(hits)==1 else []
    else:
        picks=[]
        for i,frame in enumerate(frames[1:],1):
            if mag(frame)!=440 or det(frame)!='bse':
                continue
            for h in pad_crack.candidates(pixels(frame),pitch(frame)):
                picks.append((i,h))
        picks.sort(key=lambda k:-k[1]['rank_score'])
    if not picks and len(frames)<=len(groups):
        return scans('The survey does not isolate one crack. Inspect the pad interiors in sections.',
                     *(dict(frame=0,pixel=list(point),mag=440,spot=4,dwell_us=5,
                            contrast=30,brightness=-11) for point in groups[len(frames)-1:]))
    if not picks or (len(picks)>1 and picks[0][1]['rank_score']<1.4*picks[1][1]['rank_score']):
        return dict(hold='The pad sections do not yield a unique candidate.')
    i,h=picks[0]
    # Keep about 550 pixels along the crack so the ends stay in view.
    zoom=max(1000,min(2100,round(550*mag(frames[i])/h['span_px'])))
    return scans('Center the candidate crack and confirm both ends.',dict(frame=i,pixel=h['image_xy'],
                 mag=zoom,spot=4,dwell_us=8,contrast=28,brightness=-10))


def square(q,frames):
    wide=frames[0]
    s=lens_square.survey(pixels(wide),wide[1],q)
    if s['status']!='zoom':
        return dict(hold='Review the survey to identify a unique square inside the lens.')
    if len(frames)==1:
        z=s['zoom']
        return scans('Zoom in on the square inside the circular lens.',dict(frame=0,pixel=s['image_xy'],
                     mag=z['mag'],spot=z['spot'],detector='bse',hv=z['hv']))
    f=frames[-1]
    result=lens_square.measure(pixels(f),f[1],s)
    if result['status']=='review':
        if q==6:
            return dict(pixel=result['image_xy'],reason='All four edges are stable. Use the center of the bare substrate square.')
        return dict(value=result['side_um'],reason='All four film edges are stable. Average the horizontal and vertical side lengths.')
    if len(frames)==2:
        if q==6:
            return scans('Edge selection varies across segments. Rescan the four sides of the square.',dict(mag=900,dwell_us=6,spot=6,hv=12000))
        return scans('Widen the view to verify the film edge.',dict(mag=round(mag(f)*.8),dwell_us=6,spot=5))
    return dict(hold='The four edges remain inconsistent after rescanning.')


def propose(q,frames):
    if q not in (2,3,6,7):
        return dict(hold='unsupported question')
    if not frames:
        initial=dict(reference=True,mag=100,x=0,y=-200 if q==2 else 0)
        if q==2:
            return scans('Acquire two BSE survey fields.',initial,dict(y=200))
        return scans('Acquire a centered BSE survey.',initial)
    if len(frames)>8:
        return dict(hold='The frame count exceeds the offline plan.')
    if mag(frames[0])!=100 or det(frames[0])!='bse':
        return dict(hold='The standard 100× survey is missing.')
    if q==2:
        return particle(frames)
    if frames[-1][1]['readouts']['charging']:
        return dict(hold='The current frame has a charging warning.')
    return pad(frames) if q==3 else square(q,frames)


def main():
    try:
        q,run=map(int,sys.argv[1:])
        if q not in (2,3,6,7) or run<=0:
            raise ValueError('expected Q=2/3/6/7 and positive run')
        result=propose(q,history(q,run))
        return json.dumps(result,ensure_ascii=False,allow_nan=False)
    except (ValueError,KeyError,OSError,IndexError,TypeError,ArithmeticError) as exc:
        return json.dumps(dict(hold=str(exc)),ensure_ascii=False)


if __name__=='__main__':
    print(main())
