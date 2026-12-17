"""Locked before Q9 R17–21. Diagnostic and independent candidate, no submission."""
from statistics import median
if __package__:
    from .angle_guard import advise
else:
    from angle_guard import advise


def recommend(report):
    flags = advise(report)
    valid = set(report['paired_sites'])
    last = {(r['site'], r['detector']):r for r in report['frames'] if r['site'] in valid}
    def pooled_cross_site(key):
        vals = []
        for site in valid:
            arr = [row[key] for (s, _),row in last.items() if s==site and row.get(key)]
            if arr:
                vals.append(median(arr))
        return median(vals) if len(vals)>=2 else None
    c, f = map(pooled_cross_site, ('contact','falloff'))
    # The contact edge is closer to the outer foot than the bright ridge.
    # Falloff regularizes the estimate for diffuse edges. This is empirical.
    candidate = None
    if c and f and not report.get('excluded'):
        candidate = round(c if flags['shared_bias_risk'] else .7*c+.3*f, 6)
    return dict(value=candidate, contact=c, falloff=f, guard=flags,
                requires_review=True, automatic_submission=False)
