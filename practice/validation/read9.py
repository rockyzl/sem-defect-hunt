"""Private Q9 read-only diagnostic, python -B read9.py R [--json].

No submission values, verdicts, network, control, or file writes. Paired
detectors can share a systematic error. The sensitivity interval covers only
the observed conventions and is neither a confidence interval nor a true bound.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import taper
import ridge_pair
import rim_falloff

DETS = ('inlens', 'etd')
METHODS = ('ridges', 'falloff', 'contact')

def contact(p, pitch, radius):
    # p is already averaged over one angular sector.
    sigma = max(1., .003 / pitch)
    p = nd.gaussian_filter1d(p, sigma)
    k = int(math.ceil(2*sigma))
    core = np.median(p[:int(.65*radius)])
    bg = np.median(p[-2*k:])
    amp = p.max() - max(core, bg)
    if amp <= 0 or abs(core-bg) > .35*amp:
        return
    g = np.gradient(p)
    first = np.argmax(p > core+.5*amp)
    last = len(p)-1-np.argmax(p[::-1] > bg+.12*amp)
    if first < 3*k or last+2*k >= len(p):
        return
    i = first-2*k + np.argmax(g[first-2*k:first+2*k+1])
    if abs(i-first)>=2*k or not .7*radius < i < 1.4*radius:
        return
    # Outer transition must lead to the sustained dark background.
    idx = np.arange(max(i+k, last-3*k), last+k)
    valid = idx[(g[idx] < g[idx-1]) & (g[idx] <= g[idx+1]) & (-g[idx]*sigma > .045*amp)]
    if not len(valid):
        return
    j = valid[-1]
    if (g[i]*sigma < .045*amp or j-i < 2*k or p[i:j].min() < bg+.025*amp
            or p[j+2*k:].max() > bg+.15*amp):
        return
    return i, j


def measure(a, pitch):
    """Lengths measured independently per angular sector, then summarized."""
    a = np.asarray(a, dtype=float)
    b = nd.gaussian_filter(a, 2)
    lo, hi = np.percentile(b, [10, 95])
    centers = list(taper._tops(b, lo + .4*(hi-lo)))
    info = dict.fromkeys(METHODS)
    info.update(n_ridges=0, n_falloff=0, n_contact=0)
    if len(centers) != 1:
        return dict(**info, issue='one complete top required')
    y, x, radius = centers[0]
    limit = int(min(y, x, a.shape[0]-y, a.shape[1]-x))
    info['center_px'] = [round(float(x), 1), round(float(y), 1)]
    if limit <= radius + 15:
        return dict(**info, issue='recenter pillar')
    pp = taper._profiles(a, y, x, limit)
    spread = hi-lo
    sigma = max(1., .003/pitch)
    marks = {}
    for key, fn in (
        ('ridges', lambda p: ridge_pair._pair(p, radius, spread)),
        ('falloff', lambda p: rim_falloff._sector(p, radius, spread, sigma)),
        ('contact', lambda p: contact(p, pitch, radius))):
        pairs = [v for p in pp if (v := fn(p)) is not None]
        info['n_'+key] = len(pairs)
        if len(pairs) < 12:
            continue
        u, v = np.array(pairs).T
        w = v-u
        m = float(np.median(w))
        mad = float(np.median(abs(w-m)))
        if key == 'ridges' and any(np.percentile(abs(t-np.median(t)), 75) > .1*np.median(t)
                                   for t in (u, v, w)):
            continue
        if key != 'ridges' and (m <= 3*sigma or mad > .1*m):
            continue
        marks[key] = dict(top_nm=round(float(np.median(u))*pitch*1000, 2),
                          base_nm=round(float(np.median(v))*pitch*1000, 2),
                          width_nm=round(m*pitch*1000, 2), mad_nm=round(mad*pitch*1000, 2))
        info[key] = math.atan(m*pitch/taper.HEIGHT_UM)
    info['marks'] = marks
    return info


def inspect(run):
    directory = ROOT / f'q9r{run}'
    frames, positions, current, excluded = [], {}, {}, []
    optics = {}
    seen = set()
    for line in (directory/'trace.jsonl').read_text().splitlines():
        if '"frame"' not in line or '"image"' not in line:
            continue
        t = json.loads(line)
        if 'frame' not in t or t['mag']<100000 or t['det'] not in DETS:
            continue
        path = directory / t['image']
        if path.resolve().parent != directory.resolve() or path.suffix != '.png':
            raise ValueError('Unexpected image path')
        state = json.loads(path.with_suffix('.json').read_text())
        z, c = state['readouts'], state['controls']
        det = c['detector']
        if (z['charging'] or z['touchAlarm'] or not z['beam']
                or det!=t['det'] or any(c[k]!=0 for k in ('tilt','rot','srot','bsX','bsY'))
                or z['scan']['frame'] in seen):
            excluded.append(t['frame'])
            continue
        seen.add(z['scan']['frame'])
        key = c['stageX'], c['stageY']
        site = positions.setdefault(key, len(positions)+1)
        pitch = z['pixel']*1e6
        with Image.open(path) as image:
            info = measure(image, pitch)
        optics[site, det] = tuple(c[k] for k in ('mag','focus','hv','spot','stigX','stigY'))
        row = dict(frame=t['frame'], site=site, detector=det, mag=t['mag'],
                   pitch_nm=pitch*1000, **info)
        current[site, det] = row
        frames.append(row)
    pairs = [s for s in positions.values() if all((s,d) in current for d in DETS)
             and optics[s, DETS[0]] == optics[s, DETS[1]]]
    problems = []
    if len(pairs)<2:
        problems.append('need >=2 paired pillars with matching optics')
    if any(math.dist(a,b)<2.5e-7 for a in positions for b in positions if a!=b):
        problems.append('resolve nearly identical stage sites')
    if excluded:
        problems.append('check excluded frames and synchronization')
    stats, estimates = {}, []
    for method in METHODS:
        values = {d: {s:current[s,d][method] for s in pairs if current[s,d][method] is not None}
                  for d in DETS}
        shared = sorted(values[DETS[0]].keys() & values[DETS[1]].keys())
        angles = [[values[d][s] for d in DETS] for s in shared]
        gap = max((max(v)/min(v)-1 for v in angles), default=None)
        stats[method] = dict(paired_sites=shared, max_pair_gap=gap)
        for det, by_site in values.items():
            vals = list(by_site.values())
            stats[method][det] = [len(vals), median(vals) if vals else None]
            if len(vals)>=2:
                m = median(vals)
                estimates.append(m)
                if max(abs(v/m-1) for v in vals)>.10:
                    problems.append(f'{det} {method} varies by site')
        if gap is not None and gap>.10:
            problems.append(f'{method} detector gap >10%')
    if len(stats['contact']['paired_sites'])<2:
        problems.append('recenter or refocus to locate both transitions')
    if not any(len(stats[m]['paired_sites'])>=2 for m in ('ridges','falloff')):
        problems.append('need another edge definition on paired sites')
    summary = dict(frames=frames, excluded=excluded, paired_sites=pairs, summary=stats,
                   sensitivity=None, review_rad=None, reasons=problems)
    if estimates:
        # Equal worst-case relative deviation from either endpoint. This is
        # conditional on the unknown angle lying among these conventions.
        lo, hi = min(estimates), max(estimates)
        center = 2*lo*hi/(lo+hi)
        mismatch = (hi-lo)/(hi+lo)
        summary['sensitivity'] = dict(low=lo, high=hi, center=center, worst=mismatch)
        if mismatch>.10:
            problems.append('no shared 10% support across definitions')
        if not problems:
            summary['review_rad'] = center
    return summary


def display(report):
    def fmt(v):
        return '-' if v is None else f'{v:.5f}'
    print('Frame/site/det    ridges|n    falloff|n   contact|n   top/base/width/MAD (contact nm)')
    for r in report['frames']:
        print(f"F{r['frame']} S{r['site']} {r['detector']:6}",
              *(f"{fmt(r[m]):>8}|{r['n_'+m]:02d}" for m in METHODS),
              list(r.get('marks',{}).get('contact',{}).values()) or r.get('issue','-'))
    print('Matched sites', report['paired_sites'], 'excluded',report['excluded'])
    for m, stat in report['summary'].items():
        gap = stat['max_pair_gap']
        print(m, *(f'{d} {fmt(stat[d][1])} ({stat[d][0]})' for d in DETS),
              'both',stat['paired_sites'],'max detector gap', '-' if gap is None else f'{gap:.1%}')
    b = report['sensitivity']
    if b:
        print('Definition sensitivity (not calibrated bounds)',fmt(b['low']),fmt(b['high']),
              f"minimax relative difference {b['worst']:.1%}")
    if report['reasons']:
        print('HOLD', ' / '.join(report['reasons']))
        print('Review focus and stigmation. After changing optics, repeat both detector views.')
    else:
        print('For visual review only',fmt(report['review_rad']),
              'rad. Confirm same pillar, intact top and complete outer edge on both detectors.')
    print('Use --json for all radius marks. Shared detector bias remains possible.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=int)
    p.add_argument('--json', action='store_true')
    args = p.parse_args()
    report = inspect(args.run)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)
