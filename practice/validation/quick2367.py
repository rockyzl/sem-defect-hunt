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
        return scans('补齐第二个总览',dict(y=200))
    if len(frames)==2:
        spots = []
        for frame in frames:
            spots.extend(wide_particle.isolated(pixels(frame),frame[1]))
        x,y = wide_particle.choose(spots)[0]['stage_um']
        return scans('双视野去重选取孤立颗粒，同台拍摄两通道',
                     dict(x=x,y=y,mag=5000,spot=3,dwell_us=9),
                     dict(detector='etd',spot=3,mag=5300,dwell_us=4,contrast=35))
    bse = [f for f in frames[2:] if det(f)=='bse' and mag(f)>100
           and f[1]['readouts']['charging'] is False]
    if not bse:
        return dict(hold='缺少未充电的 BSE 细节图')
    b = bse[-1]
    e = frames[-1]
    if det(e)=='bse':
        return scans('同台补拍低剂量 ETD',dict(detector='etd',spot=3,mag=5300,
                                               dwell_us=4,contrast=35))
    if det(e)!='etd' or math.dist(stage(b),stage(e))>.001:
        return dict(hold='双通道台位不一致')
    if e[1]['readouts']['charging']:
        if len(frames)==4:
            return scans('充电图已弃用，待警告解除后同台降低剂量复拍一次',
                         dict(detector='etd',spot=3,mag=5300,dwell_us=2,contrast=35))
        return dict(hold='复拍仍有充电警告')
    a, et = pixels(b), pixels(e)
    check=particle_size.radial_check(a,pitch(b),et,pitch(e))
    if check['review']:
        return dict(hold='双通道径向边缘不一致')
    try:
        disk=particle_size.measure(et,pitch(e))
    except ValueError:
        disk=None
    if disk and not disk['review'] and abs(disk['diameter_um']/check['bse_um']-1)>.08:
        return dict(hold='ETD 独立拟合与 BSE 偏差过大')
    return dict(value=check['mean_um'],reason='未充电 BSE 圆盘与同台 ETD 径向外沿取均值')


def pad(frames):
    current=frames[-1]
    if det(current)!='bse':
        return dict(hold='焊盘定位需要 BSE')
    if mag(current)>440:
        hits=pad_crack.candidates(pixels(current),pitch(current))
        if len(hits)==1:
            h=hits[0]
            if (h['span_px']>=20 and h['contrast_z']>=4 and
                    all(4<u<1020 and 4<v<764 for u,v in h['tips_xy'])):
                return dict(pixel=h['image_xy'],reason='高倍图仅一条完整裂纹，取中心线弧长中点')
        if mag(current)>1500:
            return scans('缺少完整裂纹，放宽视野复核端点',dict(mag=1300))
        return dict(hold='高倍未能确认唯一完整裂纹')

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
        return scans('总览未确定唯一裂纹，分区检查焊盘内部',
                     *(dict(frame=0,pixel=list(point),mag=440,spot=4,dwell_us=5,
                            contrast=30,brightness=-11) for point in groups[len(frames)-1:]))
    if not picks or (len(picks)>1 and picks[0][1]['rank_score']<1.4*picks[1][1]['rank_score']):
        return dict(hold='焊盘分区无唯一候选')
    i,h=picks[0]
    # Keep about 550 pixels along the crack so the ends stay in view.
    zoom=max(1000,min(2100,round(550*mag(frames[i])/h['span_px'])))
    return scans('将候选裂纹移到中心，确认两端',dict(frame=i,pixel=h['image_xy'],
                 mag=zoom,spot=4,dwell_us=8,contrast=28,brightness=-10))


def square(q,frames):
    wide=frames[0]
    s=lens_square.survey(pixels(wide),wide[1],q)
    if s['status']!='zoom':
        return dict(hold='透镜内没有唯一方块，需复查总览')
    if len(frames)==1:
        z=s['zoom']
        return scans('仅放大圆形透镜内的方块',dict(frame=0,pixel=s['image_xy'],
                     mag=z['mag'],spot=z['spot'],detector='bse',hv=z['hv']))
    f=frames[-1]
    result=lens_square.measure(pixels(f),f[1],s)
    if result['status']=='review':
        if q==6:
            return dict(pixel=result['image_xy'],reason='四边稳定，取裸基底方块中心')
        return dict(value=result['side_um'],reason='膜面方块四边稳定，取横纵边长均值')
    if len(frames)==2:
        if q==6:
            return scans('分段选边不稳，复拍方块四边',dict(mag=900,dwell_us=6,spot=6,hv=12000))
        return scans('扩大视野复核薄膜边缘',dict(mag=round(mag(f)*.8),dwell_us=6,spot=5))
    return dict(hold='复拍后仍未通过四边一致性检查')


def propose(q,frames):
    if q not in (2,3,6,7):
        return dict(hold='unsupported question')
    if not frames:
        initial=dict(reference=True,mag=100,x=0,y=-200 if q==2 else 0)
        if q==2:
            return scans('双视野 BSE 总览',initial,dict(y=200))
        return scans('居中 BSE 总览',initial)
    if len(frames)>8:
        return dict(hold='采图次数超过离线方案范围')
    if mag(frames[0])!=100 or det(frames[0])!='bse':
        return dict(hold='缺少标准 100× 总览')
    if q==2:
        return particle(frames)
    if frames[-1][1]['readouts']['charging']:
        return dict(hold='当前帧存在充电警告')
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
