"""Offline evidence review for SEM tasks 4, 5, 8 and 9. Never submits.

Create a blank checklist with --template Q [scan.json]. Supply a saved
{controls, readouts} scan summary as state (SI units). Fill in observations,
then run with the completed JSON file or pipe one object to stdin. For review,
exit 0 means ready for a human check, 1 means inspect again, 2 means invalid
input syntax or I/O.

fresh confirms a complete refresh after the last control change. visible and
sharp require a human check of the whole target and its defining edges on
that frame, including orthogonal reference edges for focus/astigmatism.
All task-specific flags are explicit observations, never inferred from focus.
For Q5, verify contact_a and contact_b at opposite boundaries of the same
particle on two different adjacent M3 tracks.

Q4/5/8: span_px is the measured target span (maximum diameter for Q8), not
the surrounding wire width or a blur halo. center_px uses native [u,v] from
the top left. repeat_um is an independent, registered [x,y] stage estimate
of the same target. uncertainty_um is a positive radial allowance for
remaining center-picking, drift and calibration errors beyond pixel rounding.

Q9: radii_px contains [top,base] radii for at least two different pillars
in the same frame. edge_error_px is a positive per-radius allowance for
selecting the physical edge instead of the nearby bright ring. The angular
range tests sensitivity under those assumptions, not a confidence interval.
"""
import argparse
import json
import math
from statistics import median
import sys


# Task limits from docs/task-audit.md. Extra review policies are local heuristics.
LOCATION_UM = {4: .6, 5: .6, 8: .45}
MIN_SPAN_PX = 15
REVIEW_SPAN_PX = 20  # Leave room for edge ambiguity. See docs/particle-practice.md.
HEIGHT_UM = .6
ANGLE_TOLERANCE = .10
OBSERVATIONS = {
    4: ('m4', 'full_width_break'),
    5: ('m3', 'metal_particle', 'adjacent_tracks', 'contact_a', 'contact_b'),
    8: ('in_comb_gap', 'isolated'),
    9: ('test_array', 'outer_edge_resolved'),
}


def _obj(value):
    return value if isinstance(value, dict) else {}


def template(q, state=None):
    """Copy only the required scan fields and leave missing observations null."""
    state = _obj(state)
    c, r = _obj(state.get('controls')), _obj(state.get('readouts'))
    controls = {k: c.get(k) for k in 'res mag tilt rot srot bsX bsY stageX stageY'.split()}
    readouts = {k: r.get(k) for k in 'mag pixel beam touchAlarm charging'.split()}
    readouts['stage'] = {k: _obj(r.get('stage')).get(k) for k in ('x', 'y', 'tilt', 'rot')}
    readouts['scan'] = {'frozen': _obj(r.get('scan')).get('frozen')}
    record = dict(q=q, state=dict(controls=controls, readouts=readouts),
                  fresh=None, visible=None, sharp=None)
    record.update(dict.fromkeys(OBSERVATIONS[q]))
    if q in LOCATION_UM:
        record.update(span_px=None, center_px=[None, None], repeat_um=[None, None],
                      uncertainty_um=None)
    else:
        record.update(radii_px=[[None, None], [None, None]], edge_error_px=None)
    return record


def _finite(value):
    return type(value) in (int, float) and -math.inf < value < math.inf


def _pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_finite, value))


def _frame(state, checks):
    """Validate the unshifted, normal-incidence geometry used by localize.locate."""
    c, r = _obj(state.get('controls')), _obj(state.get('readouts'))
    stage = _obj(r.get('stage'))
    mag, pitch = r.get('mag'), r.get('pixel')
    checks['scan'] = (r.get('beam') is True and r.get('touchAlarm') is False
                      and _obj(r.get('scan')).get('frozen') is False)
    checks['no_charging'] = r.get('charging') is False
    checks['geometry'] = (
        c.get('res') == '1024x768'
        and all(_finite(v) and abs(v) <= 1e-10 for v in (
            c.get('tilt'), c.get('rot'), c.get('srot'), c.get('bsX'), c.get('bsY'),
            stage.get('tilt'), stage.get('rot'))))
    checks['scale'] = (
        _finite(mag) and 100 <= mag <= 500000 and c.get('mag') == mag
        and _finite(pitch) and 0 < pitch < 1e-5
        and math.isclose(pitch, .127 / (1024 * mag), rel_tol=.002))
    return c, stage, pitch * 1e6 if checks['scale'] else None


def _location(e, controls, stage, pitch, checks, metrics):
    tol = LOCATION_UM[e['q']]
    span, center = e.get('span_px'), e.get('center_px')
    repeat, uncertainty = e.get('repeat_um'), e.get('uncertainty_um')
    size_ok = _finite(span) and 0 < span <= 1280  # native image diagonal
    checks['minimum_span'] = size_ok and span >= MIN_SPAN_PX
    checks['size_margin'] = size_ok and span >= REVIEW_SPAN_PX
    checks['inside_frame'] = (size_ok and _pair(center)
                              and all(span / 2 <= v <= n - span / 2
                                      for v, n in zip(center, (1024, 768))))
    metrics.update(tolerance_um=tol, minimum_px=MIN_SPAN_PX, review_px=REVIEW_SPAN_PX)
    if size_ok:
        metrics['span_px'] = span
    if e['q'] == 8:
        checks['submicron'] = size_ok and pitch is not None and span * pitch < 1
        if size_ok and pitch is not None:
            metrics['diameter_um'] = span * pitch

    origin = [stage.get('x'), stage.get('y')]
    desired = [controls.get('stageX'), controls.get('stageY')]
    checks['stage'] = (_pair(origin) and _pair(desired)
                       and all(abs(x) <= .0006 for x in origin + desired)
                       and math.dist(origin, desired) <= 1e-10)
    checks['repeat'] = _pair(repeat) and all(abs(x) <= 600 for x in repeat)
    checks['uncertainty'] = _finite(uncertainty) and 0 < uncertainty <= tol
    checks['location_budget'] = False
    if not (checks['geometry'] and checks['inside_frame'] and checks['stage']
            and pitch is not None):
        return
    xy = [x * 1e6 + (mid - v) * pitch for x, mid, v in zip(origin, (512, 384), center)]
    checks['stage_range'] = all(abs(v) <= 600 for v in xy)
    if checks['repeat'] and checks['uncertainty']:
        delta = math.dist(xy, repeat)
        # Conservative sum. Repeated picks can still share a systematic bias.
        budget = delta + uncertainty + pitch / math.sqrt(2)
        metrics.update(repeat_delta_um=delta, location_budget_um=budget)
        checks['location_budget'] = budget <= tol
    return {'stage_m': [x * 1e-6 for x in xy]}


def _angle(e, pitch, checks, metrics):
    pairs, error = e.get('radii_px'), e.get('edge_error_px')
    checks['pillar_radii'] = (isinstance(pairs, list) and len(pairs) >= 2
                              and all(_pair(p) and 0 < min(p) <= max(p) <= 384
                                      for p in pairs))
    checks['edge_error'] = _finite(error) and 0 < error < 384
    checks['angle_budget'] = False
    metrics.update(height_um=HEIGHT_UM, relative_tolerance=ANGLE_TOLERANCE)
    if not (checks['geometry'] and checks['pillar_radii'] and checks['edge_error']
            and pitch is not None):
        return
    # At least half a pixel per boundary. Perturb the two radii in opposite directions.
    margin = max(.5, error)
    differences = [base - top for top, base in pairs]
    checks['consistent_taper'] = min(differences) > 0 or max(differences) < 0
    spans = [abs(v) for v in differences]
    checks['edges_separated'] = min(spans) > 2 * margin and min(map(min, pairs)) > margin
    if not checks['edges_separated']:
        return
    angles = [math.atan2(d * pitch, HEIGHT_UM) for d in spans]
    value = median(angles)
    lo = math.atan2((min(spans) - 2 * margin) * pitch, HEIGHT_UM)
    hi = math.atan2((max(spans) + 2 * margin) * pitch, HEIGHT_UM)
    # Each endpoint plays the role of a possible true value in the relative error.
    worst = max((value - lo) / lo, (hi - value) / hi)
    metrics.update(pillars=len(pairs), angle_range_rad=[lo, hi],
                   edge_allowance_px=margin, worst_relative_change=worst)
    checks['angle_budget'] = worst <= ANGLE_TOLERANCE
    return {'angle_rad': value}


def assess(record):
    """Return explicit blockers. Never estimate success probability or take action."""
    e = _obj(record)
    q = e.get('q')
    checks = {'supported_task': type(q) is int and q in OBSERVATIONS}
    metrics = {}
    proposal = None
    if checks['supported_task']:
        controls, stage, pitch = _frame(_obj(e.get('state')), checks)
        checks.update({key: e.get(key) is True
                       for key in ('fresh', 'visible', 'sharp', *OBSERVATIONS[q])})
        if q in LOCATION_UM:
            proposal = _location(e, controls, stage, pitch, checks, metrics)
        else:
            proposal = _angle(e, pitch, checks, metrics)
    blocked = [name for name, ok in checks.items() if not ok]
    report = dict(recommendation='inspect_again', checks=checks, blocked_by=blocked,
                  metrics=metrics)
    if not blocked and proposal is not None:
        report.update(recommendation='ready_for_review', proposal=proposal)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--template', type=int, choices=OBSERVATIONS)
    parser.add_argument('file', nargs='?', help='Evidence JSON or scan summary with --template')
    args = parser.parse_args(argv)
    data = None
    try:
        if args.file:
            with open(args.file, encoding='utf-8') as handle:
                data = json.load(handle)
        elif args.template is None:
            data = json.load(sys.stdin)
        if args.template is not None:
            print(json.dumps(template(args.template, data), indent=2, allow_nan=False))
            return 0
        report = assess(data)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report['blocked_by']))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
