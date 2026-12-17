"""Read-only SEM method selection. Never executes instructions from a question or case.

The operator supplies the question or official slug, a scan with its original
state and, where relevant, a marked ROI, earlier overview or distinct site ID.
All calls are local. No branch sends a control or returns a submit permission.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import (angle_policy, lens_square, localize, pad_crack, particle_size,
                   question_route, strip_particle, taper, wide_particle, wire_gap)
    from .method_index import CaseIndex, phase
else:
    import angle_policy, lens_square, localize, pad_crack, particle_size
    import question_route, strip_particle, taper, wide_particle, wire_gap
    from method_index import CaseIndex, phase


CARDS = {c['n']:c for c in json.loads(Path(__file__).with_name('task_cards.json').read_text(encoding='utf-8'))}
# A method may appear under several tasks. Case IDs stay outside this registry.
FAMILIES = {1:'particle', 2:'particle', 3:'pad', 4:'wire', 5:'strip', 6:'square',
            7:'square', 8:'strip', 9:'taper'}
OUTPUTS = {2:'diameter_m', 7:'side_m', 9:'angle_rad'}


def _route(q, step, a, state, *, roi, overview, site, history):
    c, r = state['controls'], state['readouts']
    pitch = r['pixel']*1e6
    det = c['detector']
    def choice(method, action, hint, evidence=None):
        return dict(method=method, action=action, hint=hint, evidence=evidence)
    if q in (1,2) and step == 'survey' and det == 'bse':
        peaks = wide_particle.isolated(a, state)
        return choice('wide_particle.isolated', 'compare_views' if peaks else 'rescan',
                      '两幅总览去重后再放大，避免只选单帧最亮点。', peaks[:3])
    if q == 1 and det == 'bse' and r['mag'] in (550,900):
        v = localize.analyze(a, state)
        return choice('localize.analyze', 'zoom' if 'move' in v else 'review',
                      '核对两档亮度阈值的中心及像素跨度。', v)
    if q == 2 and step == 'detail' and r['mag'] >= 1000 and det in ('bse','etd'):
        try:
            v = particle_size.measure(a, pitch)
        except ValueError:
            if det == 'etd':
                return choice('particle_size.radial_check', 'pair_bse',
                              '轮廓不完整。先取同一位置的 BSE 圆心，再复核 ETD 剖面。')
            raise
        return choice('particle_size.measure', 'rescan' if v['review'] else 'review',
                      '按标尺比较两种探测器下的外沿，再复核等效直径。',v)
    if q == 3 and det == 'bse':
        peaks = pad_crack.candidates(a,pitch)
        if not peaks:
            return choice('pad_crack.candidates', 'rescan', '分组扫描焊盘，低倍漏检时尝试 440×。')
        return choice('pad_crack.candidates', 'review' if step == 'detail' and len(peaks)==1 else 'zoom',
                      '高倍查看两个端点，排除边框和引线，再量弧长中点。', peaks)
    if q in (4,5,8):
        if step == 'detail':
            return choice('submit_guard.assess', 'annotate',
                          '需确认层号、清晰度、结构关系和另一次中心读数。当前帧不能单独授权提交。')
        if roi is None or step != 'survey' or det != 'bse':
            return choice('region', 'select_roi', '先选中相应层或梳齿内部的条带，并提供搜索倍率的 BSE 图。')
        if q == 4:
            peaks = wire_gap.candidates(a, pitch, bounds_px=roi)
            return choice('wire_gap.candidates','zoom' if peaks else 'rescan',
                          '放大并核对缺口是否横跨整条导线。',peaks)
        v = strip_particle.rank(a, 'm3' if q==5 else 'comb',bounds_px=roi)
        if q == 5 and v['status'] != 'strong':
            peaks = strip_particle.survey_spots(a,bounds_px=roi)
            return choice('strip_particle.survey_spots','zoom' if peaks else 'rescan',
                          '放宽搜索到多行亮斑，放大后确认同时接触两根线。',peaks)
        return choice('strip_particle.rank','zoom' if v['status']=='strong' else 'rescan',
                      '检查两侧是否接触。桥接颗粒与间隙颗粒的判据不同。', v)
    if q in (6,7) and det == 'bse':
        if step == 'survey':
            v = lens_square.survey(a,state,q)
            return choice('lens_square.survey','zoom' if v['status']=='zoom' else 'rescan',
                          '只看超透镜内部，确认方块相对背景的明暗。',v)
        if not overview or overview.get('q') != q:
            return choice('lens_square.survey','need_overview','先提供同一样品、同一题的总览检测结果。')
        v = lens_square.measure(a,state,overview)
        return choice('lens_square.measure','review' if v['status']=='review' else 'rescan',
                      '分段验证四条边。第 6 题取中心，第 7 题取两组对边间距的均值。',v)
    if q == 9:
        if step == 'overview':
            return choice('test_array','select_roi','找到超透镜旁的测试阵列，避开主透镜。')
        if det not in ('inlens','etd'):
            return choice('test_array','rescan','用正视 InLens 或 ETD 图检查边缘。')
        if step == 'array':
            v = taper.estimate(a,pitch)
            return choice('taper.estimate','compare_views' if v['ready'] else 'zoom',
                          '在另一位置复测，外缘模糊时采集单柱高倍图。',v)
        if site is None:
            return choice('angle_policy.observe','identify_site','提供物理柱号，以免把重复拍摄当成独立柱子。')
        obs = angle_policy.observe(a,pitch,site)
        v = angle_policy.resolve([*history,obs])
        return choice('angle_policy.resolve','review' if v['angle_rad'] else 'rescan',
                      '同时比较双峰和外缘。多柱一致仍可能共同低估，尤其留意宽亮带。',dict(current=obs,decision=v))
    return choice('overview','rescan','当前成像条件不适合该方法，回到已校准的搜索视野。')


def route(question, image, state, *, roi=None, overview=None, site=None, history=(),
          index=None, exclude_run=None, digest=None, calibration=False):
    """Require controls/readouts from the same fresh native scan as image."""
    intent = question_route.resolve(question)
    q = intent['q']
    result = dict(intent=intent,action='clarify',submit=False)
    if not q:
        return result
    card = CARDS[q]
    result.update(family=FAMILIES[q], output=OUTPUTS.get(q,'stage_xy_m'),
                  trap=card['trap'], check=card['check'])
    if intent['reason'] == 'description' and q in (6,7) and isinstance(question,str):
        if any(term in question.casefold() for term in ('有没有膜','是否有膜','不确定','没弄清','not sure','unsure')):
            return dict(intent=dict(q=None,reason='uncertain_film',candidates=[6,7]),
                        action='clarify',submit=False)
    if calibration:
        return dict(result,action='calibrate')
    try:
        a = np.asarray(image)
        c,r = state['controls'],state['readouts']
        mag,pitch,det = r['mag'],r['pixel'],c['detector']
        if r.get('charging') is True:
            return dict(result,action='rescan',method='charging_check',
                        hint='当前读数提示充电。保留另一探测器的干净帧，减小剂量后复拍，暂不使用此帧测量。')
        if (det not in ('bse','etd','inlens','lvd')
                or any(not math.isfinite(c[k]) or abs(c[k]) > .0006 for k in ('stageX','stageY'))
                or any(not math.isfinite(r['stage'][k]) or abs(r['stage'][k]) > .0006 for k in ('x','y'))
                or a.shape != (768,1024) or a.dtype != np.uint16 or np.ptp(a)==0
                or c['res']!='1024x768' or mag!=c['mag'] or not 100<=mag<=500000
                or not math.isclose(pitch*mag*1024,.127,rel_tol=.002)
                or r['beam'] is not True or r['touchAlarm'] is not False
                or r['charging'] is not False or r['scan']['frozen'] is not False
                or any(not math.isfinite(c[k]) or abs(c[k])>1e-10
                       for k in ('tilt','rot','srot','bsX','bsY'))
                or any(not math.isfinite(r['stage'][k]) or abs(r['stage'][k])>1e-10
                       for k in ('tilt','rot'))):
            return dict(result,action='check_scan')
        step = phase(q,mag)
        result['phase'] = step
        result.update(_route(q,step,a,state,roi=roi,overview=overview,site=site,history=history))
    except (ValueError,TypeError,KeyError,IndexError,OverflowError):
        return dict(result,action='check_scan')
    if index is not None:
        valid_run = type(exclude_run) is int and exclude_run >= 1
        valid_hash = (isinstance(digest, str) and len(digest) == 64 and
                      all(c in '0123456789abcdef' for c in digest))
        if not (valid_run or valid_hash):
            raise ValueError('Supply original run or image SHA-256 to suppress self-matches')
        result['examples'] = index.related(q,a,det,mag,exclude_run=exclude_run,digest=digest)
    result['prompt'] = ' '.join((card['question'], result['hint'],card['trap'],card['check'],
                                 '先指出当前帧支持和反对这个判断的证据。缺少证据时给出下一次观察，不复制历史答案。'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('image',type=Path)
    parser.add_argument('--reference',nargs='+')
    parser.add_argument('--exclude-run',type=int)
    parser.add_argument('--roi',type=int,nargs=4)
    parser.add_argument('--site')
    parser.add_argument('--overview',type=Path,help='JSON survey evidence from the same sample')
    args = parser.parse_args()
    index = CaseIndex(args.reference) if args.reference else None
    overview = json.loads(args.overview.read_text()) if args.overview else None
    state = json.loads(args.image.with_suffix('.json').read_text())
    with Image.open(args.image) as im:
        report = route(args.question,np.asarray(im),state,index=index,exclude_run=args.exclude_run,
                       site=args.site,roi=args.roi,overview=overview,
                       digest=hashlib.sha256(args.image.read_bytes()).hexdigest())
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
