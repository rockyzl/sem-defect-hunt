"""Post-batch Q9 review wrapper. No live use has been evaluated.

Keep review9.advise immutable so that its prospective results remain auditable.
The weak outer ring and integrated brightness share a common image. Agreement
of these two cues cannot establish the physical boundary.
"""
if __package__:
    from .review9 import advise as trial_advice
else:
    from review9 import advise as trial_advice


def review(metrics):
    prior = trial_advice(metrics)
    if metrics.get('area_review') == 'narrow or halo, independent view required':
        return dict(route='resolve narrow band independently', review_rad=None,
                    submit=False, needs_independent_boundary=True)
    return dict(**prior, needs_independent_boundary=prior['review_rad'] is None)
