"""Frozen Q9 comparison value for ordinary bands only. No online actions."""
import math


def recommend(x):
    """Reject narrow bands. Cross-check the edge route against integrated light.

    With two positive estimates the harmonic mean equalizes relative error
    at those endpoints. The two estimates share pixels. This is a comparison
    rule and cannot bound error against the unobserved truth.
    """
    def positive(v):
        return type(v) in (float,int) and math.isfinite(v) and 0<v<math.pi/2

    def finish(reason,v=None):
        return dict(route=reason,rad=v,submit=False)
    if x.get('area_review')!='cross-check only':
        return finish('review profile')
    if type(x.get('n_edges'))!=int or not 4<=x['n_edges']<=6:
        return finish('too few views')
    area=x.get('area')
    primary=x.get('locked')
    outer=x.get('outer')
    if not positive(area) or not positive(outer):
        return finish('incomplete')
    if primary is None:
        label='outer'
        primary=outer
    else:
        label='edge'
    if not positive(primary):
        return finish('invalid')
    if max(area,primary,outer)/min(area,primary,outer)>1.22:
        return finish('inconsistent')
    if max(area,primary)/min(area,primary)<=1.05:
        return finish('retain '+label,primary)
    return finish('combine area and '+label,round(2*area*primary/(area+primary),6))
