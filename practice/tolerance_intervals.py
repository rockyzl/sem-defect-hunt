"""Infer possible positive scalar truths from one practice sample's feedback.

For relative tolerance t, acceptance of estimate y implies y/(1+t) <= truth
<= y/(1-t). Exclude that interval only for explicit value errors. For readable
endpoints we return closures. Never substitute a midpoint for ground truth.
"""
import math


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def bounds(submissions, tolerance):
    """Use one solved sample. Return surviving closed bounds in input units."""
    if not _positive(tolerance) or tolerance >= 1:
        raise ValueError('Expected 0 < relative tolerance < 1')
    hits, misses = [], []
    for value, feedback in submissions:
        if not _positive(value):
            raise ValueError('Invalid scalar measurement')
        interval = (value / (1 + tolerance), value / (1 - tolerance))
        if feedback == 'correct':
            hits.append(interval)
        elif feedback == 'value out of tolerance':
            misses.append(interval)
        else:
            raise ValueError('Uninformative verdict')
    if len(hits) != 1:
        raise ValueError('Expected exactly one accepted measurement')
    possible = hits
    for left, right in misses:
        remaining = []
        for a, b in possible:
            if b < left or a > right:
                remaining.append((a, b))
            else:
                if a < left:
                    remaining.append((a, left))
                if b > right:
                    remaining.append((right, b))
        possible = remaining
    if not possible:
        raise ValueError('Inconsistent verdicts at this tolerance')
    return possible


def deviation_range(estimate, intervals):
    """Bounds on absolute relative error, without estimating an exact truth."""
    if not _positive(estimate) or not intervals:
        raise ValueError('Missing estimate or truth bounds')
    errors = []
    for a, b in intervals:
        if not (_positive(a) and _positive(b) and a <= b):
            raise ValueError('Invalid bounds')
        errors.extend((abs(estimate / a - 1), abs(estimate / b - 1)))
        if a <= estimate <= b:
            errors.append(0.)
    return min(errors), max(errors)
