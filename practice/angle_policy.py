"""Q9 first-attempt rule. Offline only. One voice per distinct pillar.

Call resolve() on high-magnification observations and optionally array views.
Sites must identify physical pillars across repeats. array_angles are estimates
from taper.estimate on overview frames with at least three resolved pillars.
All angles are in radians. No server verdicts or known answers are used.
"""
from collections import defaultdict
import math
from statistics import median

if __package__:
    from . import ridge_pair, rim_falloff
else:
    import ridge_pair
    import rim_falloff


def observe(image, pitch_um, site):
    return dict(site=site, ridges=ridge_pair.estimate(image, pitch_um)['angle_rad'],
                falloff=rim_falloff.measure(image, pitch_um)['angle_rad'])


def _validate(v):
    if type(v) not in (int, float) or not 0 < v < math.pi / 2:
        raise ValueError("Expected a positive angle below pi/2")
    return v


def resolve(observations, array_angles=()):
    groups = {name: defaultdict(list) for name in ('ridges', 'falloff')}
    for obs in observations:
        site = obs['site']
        if type(site) not in (int, str) or site == '':
            raise ValueError("Missing pillar label")
        for key, group in groups.items():
            if obs[key] is not None:
                group[site].append(_validate(obs[key]))
    summaries = {}
    for key, group in groups.items():
        values = [median(v) for v in group.values()]
        if values:
            center = median(values)
            summaries[key] = dict(sites=len(values), angle_rad=center,
                                  max_deviation=max(abs(x / center - 1) for x in values))
    arrays = [_validate(v) for v in array_angles if v is not None]
    result = dict(method=None, angle_rad=None, sites=summaries, array_frames=len(arrays),
                  reason="insufficient independent pillars")
    eligible = [k for k in groups if k in summaries and summaries[k]['sites'] >= 2]
    if eligible:
        # Compare both methods if each has replication. Do not cherry-pick
        # a subset of sectors or sites after seeing disagreement.
        if any(summaries[k]['max_deviation'] > .10 for k in eligible):
            return {**result, 'reason': 'pillar disagreement'}
        angles = [summaries[k]['angle_rad'] for k in eligible]
        if max(angles) > min(angles) * 1.10:
            return {**result, 'reason': 'boundary disagreement'}
        return {**result, 'method': eligible[0], 'angle_rad': angles[0],
                'reason': 'replicated high-magnification measurement'}
    if len(arrays) >= 2:
        if max(arrays) > min(arrays) * 1.10:
            return {**result, 'reason': 'array disagreement'}
        return {**result, 'method': 'array', 'angle_rad': median(arrays),
                'reason': 'two resolved array views'}
    return result
