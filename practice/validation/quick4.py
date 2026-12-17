"""Read-only Q4 planner. Run python -B quick4.py R after each batch.

The caller handles gun setup, alignment readouts after each survey, and the
five 6100x corner views at the measured focus. No answer records are used.
"""
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
SURVEY = [
    dict(reference=True, mag=630, spot=3, dwell_us=3, contrast=50,
         brightness=2, x=-468, y=-82, hv=3200, scX=0, scY=0, apX=0, apY=0),
    dict(y=50, scX=.45, apX=.45),
    dict(y=181, scX=0, scY=.45, apX=0, apY=.45),
    dict(x=-600, y=600, tilt_deg=30, scX=-.45, scY=0, apX=-.45, apY=0),
]


def frames(folder):
    trace = folder / 'trace.jsonl'
    if not trace.exists():
        return []
    with trace.open() as stream:
        return [json.loads(line) for line in stream if '"frame"' in line and '"cmd"' in line]


def read_image(folder, t):
    from PIL import Image
    import numpy as np
    path = (folder / t['image']).resolve()
    if path.parent != folder or path.suffix != '.png':
        raise ValueError('Expected a local PNG')
    with Image.open(path) as im:
        a = np.asarray(im, dtype=float)
    if a.shape != (768, 1024):
        raise ValueError('Expected a native 1024 by 768 image')
    return a / 256 if a.max() > 255 else a


def plan(folder, ts, *, cache=None):
    survey = [t for t in ts if t['mag'] == 630 and abs(t['xy'][0]+468) < 1
              and abs(t['tilt']) < .01]
    corner = [t for t in ts if t['mag'] == 630 and abs(t['xy'][0]+600) < 1
              and abs(t['tilt']-30) < .1]
    if not survey and not corner:
        return dict(scans=SURVEY, reason='三张 630× 覆盖 M4 导线，第四张测高度。每张之后由外层读取一次对中面板。')
    if len(survey) < 3:
        if (not corner and ts[-1] == survey[-1] and
                [round(t['xy'][1]) for t in survey] == [-82, 50][:len(survey)]):
            return dict(scans=SURVEY[len(survey):], reason='继续覆盖导线并拍倾斜角点，每张后读取对中面板。')
        return dict(hold='总览未完整覆盖，请确认三张 630× 视场及校准顺序。')
    if not corner and ts[-1] == survey[-1]:
        return dict(scans=SURVEY[3:], reason='补倾斜角点并读取对中面板。')

    if __package__:
        from .score4 import candidates
    else:
        from score4 import candidates
    if cache is None:
        groups = [candidates(read_image(folder,t), t) for t in survey]
    else:
        groups = cache.survey_candidates(survey)
    peaks = sorted((p for group in groups for p in group), key=lambda p:-p[3])
    if not peaks:
        return dict(hold='没有找到可靠的竖直导线，请检查总览和曝光。')
    detail = [t for t in ts if t['mag'] >= 3000 and abs(t['xy'][0]+468) < 35
              and abs(t['tilt']) < .01]
    if detail:
        return verify(folder, ts, detail, peaks, cache=cache)

    sweep = [t for t in ts if t['mag'] == 6100 and abs(t['xy'][0]+600) < 1
             and abs(t['tilt']) < .01]
    if len(sweep) < 5:
        return dict(hold=f'待外层完成 6100× 角点消像散标定。候选 (帧,x,y,z) {peaks[:3]}')
    sys.path.insert(0, str(BASE.parent))
    from corner_optics import estimate_stig
    s = estimate_stig([read_image(folder,t) for t in sweep[-5:]] if cache is None
                      else cache.corner_images(sweep[-5:]))
    f,x,y,z = peaks[0]
    scan = dict(frame=f, pixel=[x,y], mag=5000, detector='etd', spot=1,
                dwell_us=2, contrast=34, brightness=-6, hv=2000, tilt_deg=0,
                focus_mm=sweep[-1]['focus'], stigX=s['stigX'], stigY=s['stigY'])
    return dict(scans=[scan], reason=f'复拍最强局部暗缝。候选 (帧,x,y,z) {peaks[:3]}。')


def gaps(folder, t):
    """Find entire dark cross sections flanked by bright intact wire."""
    return find_gaps(read_image(folder, t), t)


def find_gaps(a, t):
    import numpy as np
    from scipy import ndimage as nd
    pitch = t['pitch']
    v = np.median(a, axis=0)
    bg, fg = np.percentile(v, [20,75])
    if fg-bg < 10:
        return []
    wires = nd.find_objects(nd.label(v > bg + .45*(fg-bg))[0])
    found = []
    for (s,) in wires:
        x = (s.start+s.stop-1)/2
        if not (.35 < (s.stop-s.start)*pitch < 1.8 and abs(x-512)*pitch < 4):
            continue
        wire = a[:,s]
        dark = np.mean(wire < bg + .4*(fg-bg), axis=1) > .83
        spans = nd.find_objects(nd.label(nd.binary_closing(dark))[0])
        for (g,) in spans:
            y = (g.start+g.stop-1)/2
            if not (.09 < (g.stop-g.start)*pitch < 1.6 and abs(y-384)*pitch < 4):
                continue
            if g.start < 12 or g.stop+12 > len(a):
                continue
            shoulder = min(wire[g.start-12:g.start].mean(),wire[g.stop:g.stop+12].mean())
            # Even the bright edges should vanish across the gap.
            if shoulder > fg and np.percentile(wire[g],95) < bg + .4*(fg-bg):
                found.append([round(x),round(y)])
    return found


def verify(folder, ts, detail, peaks, *, cache=None):
    cur = detail[-1]
    if ts[-1] != cur:
        return dict(hold='最近一张图不是断口复拍，请核对当前帧。')
    found = gaps(folder, cur) if cache is None else cache.wire_gaps(cur)
    if len(found) != 1:
        return dict(hold=f'当前帧未能唯一识别整线断口 {found}，请目检并对照候选 (帧,x,y,z) {peaks[:4]}。')
    xy = found[0]
    if cur['mag'] == 5000:
        return dict(scans=[dict(mag=4550)],
                    reason=f'当前图断口中心 {xy}。保持载台位置，改变倍率独立确认。')
    if len(detail) < 2 or detail[-2]['xy'] != cur['xy']:
        return dict(hold=f'当前图断口中心 {xy}，缺少同载台位置的另一倍率图。')
    prev = detail[-2]
    other = gaps(folder,prev) if cache is None else cache.wire_gaps(prev)
    def offset(p,t):
        return ((p[0]-512)*t['pitch'], (p[1]-384)*t['pitch'])
    from math import dist
    if (prev['mag'] == cur['mag'] or len(other) != 1 or
            dist(offset(other[0],prev),offset(xy,cur)) > .25):
        return dict(hold=f'双倍率断口未能相互印证，两帧像素中心 {other} 和 {xy}。')
    return dict(pixel=xy, reason='两张不同倍率的图均显示整线暗缝，上下有连续亮线，位置偏差小于 0.25 µm。')


if __name__ == '__main__':
    try:
        folder = BASE / f'q4r{int(sys.argv[1])}'
        result = plan(folder, frames(folder))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(hold=str(exc)), ensure_ascii=False))
