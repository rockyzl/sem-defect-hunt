"""Top-down Q9 review aid. Primary edge reading + independent signal check.

For paired scans using the standard optics. The area scale was fit to earlier
accepted guesses. Sector measurements share pixels and do not give confidence
intervals. All returned values require operator review, including agreement.
"""
import math


def advise(metrics):
    """Consume pre-answer diagnostics only. Never use run IDs or past verdicts."""
    def valid(v):
        return type(v) in (int,float) and math.isfinite(v) and 0 < v < math.pi/2
    def report(label, value=None):
        return dict(route=label,review_rad=value,submit=False)

    def similar(a,b,f):
        return valid(a) and valid(b) and max(a,b)/min(a,b) <= 1+f

    a,e,w=[metrics.get(k) for k in ('area','locked','outer')]
    n,k=metrics.get('n_edges'),metrics.get('n_outer')
    if (type(n)!=int or type(k)!=int or not 0<=k<=n<=6 or n<4 or
            type(metrics.get('advisory'))!=bool or not valid(a)):
        return report('check acquisition')
    if metrics.get('area_review')=='narrow or halo, independent view required':
        if k>=4 and similar(a,w,.09):
            return report('weak outer hypothesis', w)
        return report('unresolved narrow band')
    if metrics.get('area_review')!='cross-check only':
        return report('check acquisition')
    if similar(a,e,.10):
        if metrics['advisory'] and not similar(a,w,.20):
            return report('inspect conflicting edges')
        if metrics['advisory'] and a < .15 and similar(a,metrics.get('falloff'),.15):
            return report('diffuse signal check', a)
        return report('retain edge reading', e)
    if metrics['advisory'] and similar(a,w,.15) and similar(a,metrics.get('falloff'),.15):
        return report('diffuse signal check',a)
    return report('inspect conflicting edges')
