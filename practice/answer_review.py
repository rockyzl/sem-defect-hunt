"""Offline review of one routed frame. No submission or instrument access.

Callers bind the current frame, question, history and budget. Observations
require explicit fresh, visible and sharp booleans. Additional inputs:
Q1 routing.readiness from readiness.assess, Q2 routing.radial from radial_check
or paired_clean and crosscheck_um from a second detector, Q3 pad_interior and
both_tips, Q4/5/8 submit_guard fields excluding q and state, Q6 bare_substrate,
Q7 intact_film, Q9 test_array, outer_edge_resolved and boundary_angle_rad from
a separate physical boundary check (not a copy of an estimator). Cross-checks
are conservative review heuristics, not a guarantee of challenge acceptance.
"""
import math

if __package__:
    from . import submit_guard
else:
    import submit_guard


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _positive(x):
    return _number(x) and x > 0


def _point(v, limits):
    return (isinstance(v, (list, tuple)) and len(v) == 2 and
            all(_number(x) and lo <= x <= hi for x, (lo, hi) in zip(v, limits)))


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _position(xy):
    _check(_point(xy, [(-.0006, .0006)] * 2), 'stage_range')
    return dict(x=xy[0], y=xy[1])


def _length(um):
    _check(_positive(um) and um < 1200, 'invalid_length')
    return dict(value=um * 1e-6)


def _common(q, state, route, obs):
    _check(type(q) is int and 1 <= q <= 9 and type(route['intent']['q']) is int
           and route['intent']['q'] == q and route['submit'] is False, 'task_or_route')
    _check(isinstance(obs, dict) and not {'q', 'state'}.intersection(obs), 'observation_override')
    for flag in ('fresh', 'visible', 'sharp'):
        _check(obs.get(flag) is True, flag)
    checks = {}
    ctl, stage, pitch = submit_guard._frame(state, checks)
    for key, ok in checks.items():
        _check(ok, key)
    actual, desired = [stage['x'], stage['y']], [ctl['stageX'], ctl['stageY']]
    _position(actual)
    _position(desired)
    _check(math.dist(actual, desired) <= 1e-10, 'stage_mismatch')
    _check(route['phase'] == ('pillar' if q == 9 else 'detail'), 'phase')
    methods = {1: 'localize.analyze', 2: 'particle_size.measure', 3: 'pad_crack.candidates',
               6: 'lens_square.measure', 7: 'lens_square.measure', 9: 'angle_policy.resolve'}
    if q == 2 and route['action'] == 'pair_bse':
        _check(route['method'] == 'particle_size.radial_check' and route.get('radial')
               and ctl['detector'] == 'etd', 'pair_bse')
    else:
        _check(route['method'] == methods.get(q, 'submit_guard.assess') and
               route['action'] == ('review' if q in methods else 'annotate'), 'route_action')
    return actual, pitch


def _diameter(route, v, obs):
    radial = route.get('radial')
    if radial is not None:
        a, b, m = radial['bse_um'], radial['etd_um'], radial['mean_um']
        _check(radial['review'] is False and all(map(_positive, (a, b, m)))
               and math.isclose((a+b)/2, m), 'radial_check')
        if v is not None:
            _check(v['review'] is False and _positive(v['diameter_um'])
                   and abs(v['diameter_um']/m-1) <= .04, 'radial_disagreement')
    else:
        _check(route['action'] == 'review' and v['review'] is False
               and obs.get('paired_clean') is True, 'paired_clean')
        a, b = v['diameter_um'], obs['crosscheck_um']
        _check(_positive(a) and _positive(b) and _positive(v['diameter_m'])
               and math.isclose(v['diameter_m'], a * 1e-6), 'diameter_units')
        m = a
    _check(max(abs(m/a-1), abs(m/b-1)) <= .04, 'diameter_disagreement')
    return _length(m)


def _angle(v, obs):
    _check(obs.get('test_array') is True and obs.get('outer_edge_resolved') is True,
           'edge_evidence')
    # Repeated columns can share the same bias. Check both methods and an
    # independent boundary read, reserving half the 10% tolerance for bias.
    d = v['decision']
    _check(d['method'] in ('ridges', 'falloff'), 'angle_method')
    angle = d['angle_rad']
    _check(_positive(angle) and angle < math.pi / 2, 'angle_range')
    estimates = [obs['boundary_angle_rad']]
    for method in ('ridges', 'falloff'):
        item = d['sites'][method]
        _check(type(item['sites']) is int and item['sites'] >= 2 and
               _number(item['max_deviation']) and 0 <= item['max_deviation'] <= .10,
               'pillar_replication')
        estimates.append(item['angle_rad'])
    _check(all(_positive(x) and x < math.pi/2 for x in estimates)
           and math.isclose(angle, d['sites'][d['method']]['angle_rad'])
           and max(estimates) <= min(estimates) * 1.05, 'boundary_disagreement')
    return dict(value=angle)


def _candidate(q, state, route, obs):
    origin, pitch = _common(q, state, route, obs)
    v = route.get('evidence')
    if q in (4, 5, 8):
        report = submit_guard.assess(dict(obs, q=q, state=state))
        if report['recommendation'] != 'ready_for_review':
            return None, report['blocked_by']
        return _position(report['proposal']['stage_m']), []
    if q == 2:
        return _diameter(route, v, obs), []
    if q == 9:
        return _angle(v, obs), []
    if q == 1:
        ready = route['readiness']
        _check(ready['recommendation'] == 'submit' and ready['checks']
               and all(x is True for x in ready['checks'].values()), 'readiness')
        strict = v['levels'][1]
        _check(strict['stage_um'] == v['stage_um'] and 'move' not in v, 'particle_center')
        span = strict['size_px']
    elif q == 3:
        _check(obs.get('pad_interior') is True and obs.get('both_tips') is True
               and len(v) == 1, 'crack_evidence')
        xy = v[0]['image_xy']
        _check(_point(xy, [(0,1024), (0,768)]) and _positive(v[0]['span_px'])
               and 15 <= v[0]['span_px'] <= 1280, 'crack_size')
        return _position([x + (mid-u) * state['readouts']['pixel']
                          for x, mid, u in zip(origin, (512,384), xy)]), []
    else:
        flag = 'bare_substrate' if q == 6 else 'intact_film'
        _check(obs.get(flag) is True and v['status'] == 'review' and v['q'] == q
               and all(v['checks'][k] is True for k in
                       ('four_edges','stable_edges','square','scale','center')), flag)
        span = v['axes_px']
    _check(_point(span, [(15,1024),(15,768)]), 'minimum_span')
    if q == 7:
        _check(_positive(v['side_um']) and math.isclose(v['side_um'], sum(span)*pitch/2),
               'side_units')
        return _length(v['side_um']), []
    xy = v['stage_um']
    _check(_point(xy, [(-600,600)]*2), 'stage_range')
    _check(all(0 <= mid + (x*1e6-u)/pitch <= limit for x,u,mid,limit in
               zip(origin,xy,(512,384),(1024,768))), 'outside_frame')
    return _position([u*1e-6 for u in xy]), []


def review(q, state, routing, observations):
    """Return an SI candidate for human review, never a submit instruction."""
    try:
        result, blocked = _candidate(q, state, routing, observations)
    except KeyError as exc:
        result, blocked = None, ['missing_' + str(exc.args[0])]
    except ValueError as exc:
        result, blocked = None, [str(exc)]
    except (TypeError, AttributeError, IndexError, ArithmeticError):
        result, blocked = None, ['invalid_evidence']
    return dict(action='review_candidate' if result is not None else 'inspect_again',
                blocked_by=blocked, candidate_SI=result, submit=False)
