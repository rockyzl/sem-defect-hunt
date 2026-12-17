"""Offline decision layer. No credentials, HTTP, automatic control or submit.

Construct from the unused official description BEFORE starting. Bind exactly
one already-open run. The host associates an acquisition with its run, state
and a completed fresh frame. Never infer freshness from scan.progress alone.
"""
import math

if __package__:
    from . import formal_rehearsal as rules
    from . import localize, method_router, particle_size, readiness, recovery, wide_particle
else:
    import formal_rehearsal as rules
    import localize, method_router, particle_size, readiness, recovery, wide_particle


def _stop(reason):
    return dict(action='stop', reason=reason, submit=False, candidate_SI=None)


def _within(spec, value):
    if spec.get('kind') == 'select':
        return value in spec.get('options', [])
    return (spec.get('kind') == 'number' and type(value) in (float, int)
            and math.isfinite(value) and spec['min'] <= value <= spec['max'])


def budget(run, *, reserve_s=10):
    """Local 10 s margin, not part of the competition rules. Always reserve a write."""
    if run.get('timing', 'wall') != 'wall':
        return _stop('unexpected clock')
    t, n, used = (run.get(k) for k in ('time_used','actions_used','attempts_used'))
    if not rules.room_for_answer(t, n, used):
        return _stop('invalid state, answer spent or budget exhausted')
    spare = rules.BUDGET['actions'] - n - 1
    more = spare > 0 and rules.room_for_answer(t, n, used, reserve_s)
    return dict(action='observe' if more else 'final_review_only', seconds_left=600-t,
                spare_writes=spare, submit=False)


def worthwhile(before, after, extra_seconds):
    """Compare expected points at one decision with no additional alarms.

    before/after are (probability of acceptance, mean r conditional on acceptance).
    Uncalibrated probabilities should not be passed in by a live policy.
    """
    def factor(pair):
        p, r = pair
        if not all(type(v) in (int, float) and 0 <= v <= 1 for v in (p, r)):
            raise ValueError('invalid assumptions')
        return p * (1 - .5*r)
    if type(extra_seconds) not in (int, float) or not 0 <= extra_seconds < 600:
        raise ValueError('invalid delay')
    return factor(after)*math.exp(-extra_seconds/900) > factor(before)


def next_check(q, report):
    """Suggest a discriminating observation. No automatic controls or retries."""
    if report.get('recovery'):
        return report['recovery']['next_action']
    reasons = report.get('review', {}).get('blocked_by', [])
    if report.get('method') == 'charging_check':
        return 'discard_charged_frame_reacquire_at_lower_dose'
    if report['action'] == 'identify_site':
        return 'identify_distinct_pillar'
    if 'sharp' in reasons or 'no_charging' in reasons:
        return 'inspect_focus_and_charge'
    if any(reason in reasons for reason in ('minimum_span','size_margin','crack_size')):
        return 'increase_optical_magnification'
    if q == 9 and report.get('method') == 'angle_policy.resolve':
        return 'independent_boundary_check_or_change_detector'
    if q == 2 and report.get('method','').startswith('particle_size.'):
        return 'acquire_other_detector_same_position'
    if q in (4,5,8) and report.get('phase') == 'detail':
        return 'verify_topology_and_repeat_center'
    return report['action']


class CompetitionAgent:
    def __init__(self, description, *, index=None):
        self.profile = rules.check(description)
        self.cid, self.q = self.profile['id'], self.profile['local_q']
        self.locked = set(description['locked'])
        self.index, self._bound = index, None
        self._frame = -1
        self._time, self._writes = 0, 0
        self._over, self._disk = None, None
        self._repeat_disk = None
        self._pairs = recovery.PillarPairs()
        self._specs = None
        self._surveys, self._pillars, self._arrays = {}, [], []
        self._closed = False

    def bind(self, cid, run_id):
        if cid != self.cid or self._bound is not None or not isinstance(run_id, str) or not run_id.strip():
            raise ValueError('expected one matching run')
        self._bound = run_id

    def _status(self, run_id, state):
        if self._closed or self._bound is None or run_id != self._bound:
            return _stop('wrong or closed run')
        run = state.get('run', {})
        b = budget(run)
        if b['action'] == 'stop':
            self._closed = True
        elif run['time_used'] < self._time or run['actions_used'] < self._writes:
            return _stop('stale budget')
        else:
            self._time, self._writes = run['time_used'], run['actions_used']
        return b

    def opening(self, run_id, state, schema):
        """Propose a level BSE survey using only advertised, unlocked controls."""
        b = self._status(run_id, state)
        if b['action'] != 'observe':
            return b
        if state['readouts'].get('touchAlarm') is not False or state['readouts'].get('beam') is not True:
            return _stop('inspect instrument')
        wanted = wide_particle.FIELDS[0] if self.q in (1,2) else localize.SURVEY
        specs = {s['key']:s for s in schema['controls']}
        change = {k:v for k,v in wanted.items() if state['controls'].get(k) != v}
        if any(k in self.locked or not _within(specs.get(k, {}), v) for k,v in change.items()):
            return _stop('verify control limits')
        self._specs = specs
        return dict(b, action='prepare_survey', controls=change, refresh_required=True,
                    target=method_router.CARDS[self.q]['question'])

    def observe(self, run_id, image, state, *, fresh, roi=None, site=None,
                observations=None, exclude_run=None, digest=None, calibration=False):
        b = self._status(run_id, state)
        if b['action'] == 'stop':
            return b
        c, r = state['controls'], state['readouts']
        frame = r['scan']['frame']
        if (fresh is not True or type(frame) is not int or frame <= self._frame or
                any(not math.isclose(c['stage'+a.upper()], r['stage'][a], abs_tol=1e-10)
                    for a in ('x','y')) or c.get('reduced') or c.get('tvScan')):
            return _stop('need a complete new aligned frame')
        result = method_router.route(self.cid, image, state, roi=roi, site=site,
            overview=self._over, index=self.index,
            digest=digest, exclude_run=exclude_run, calibration=calibration)
        self._frame = frame
        result['budget'] = b
        result['candidate_SI'] = None
        evidence = dict(observations or {}, fresh=True)
        if result.get('method') == 'charging_check' and self.q == 2:
            plan = recovery.charge_plan(self._disk, state)
            result['recovery'] = plan
            self._repeat_disk = self._disk if 'prior' in plan else None
        elif result.get('method') not in (None, 'charging_check'):
            self._remember(result, image, state, evidence)
        if result['action'] in ('review','annotate','pair_bse'):
            if __package__:
                from .answer_review import review
            else:
                from answer_review import review
            result['review'] = review(self.q, state, result, evidence)
            result['candidate_SI'] = result['review']['candidate_SI']
            result['action'] = result['review']['action']
        if result.get('recovery') and result['candidate_SI'] is None:
            plan = result['recovery']
            det = plan.get('detector')
            if det and ('detector' in self.locked or
                        (self._specs is not None and not _within(self._specs.get('detector',{}), det))):
                result['recovery'] = dict(next_action='verify_independent_boundary_angle',
                                          unavailable='detector')
        if b['action'] == 'final_review_only':
            result.pop('next_field', None)
            if result['candidate_SI'] is None:
                return _stop('no verified candidate in final review')
        if result['candidate_SI'] is None:
            result['next_check'] = next_check(self.q, result)
        return result

    def _remember(self, out, image, state, obs):
        v, m = out.get('evidence'), out['method']
        r, ctl = state['readouts'], state['controls']
        if m == 'wide_particle.isolated':
            if abs(r['stage']['x']) < 1e-9 and abs(abs(r['stage']['y']) - .0002) < 1e-9:
                self._surveys[r['stage']['y'] > 0] = v
            if len(self._surveys) == 1:
                out['action'] = 'compare_views'
                next_y = wide_particle.FIELDS[int(False in self._surveys)]['stageY']
                if (self._specs and 'stageY' not in self.locked
                        and _within(self._specs.get('stageY', {}), next_y)):
                    out['next_field'] = dict(stageY=next_y)
            if len(self._surveys) == 2:
                try:
                    top = wide_particle.choose(self._surveys[False]+self._surveys[True])
                    out.update(action='zoom', target_um=top[0]['stage_um'])
                except ValueError:
                    out['action'] = 'rescan'
        if m == 'localize.analyze' and out['action']=='review' and len(self._surveys)==2:
            try:
                top = wide_particle.choose(self._surveys[False]+self._surveys[True])
                out['readiness'] = readiness.assess(top, v, state)
            except ValueError:
                out['action'] = 'rescan'
        if self.q == 2 and m.startswith('particle_size.'):
            pos = (r['stage']['x'], r['stage']['y'])
            if ctl['detector']=='bse':
                self._disk = None
                if v and not v['review'] and recovery.clean_detail(obs):
                    self._disk = dict(pos=pos, image=image.copy(), pitch=r['pixel']*1e6,
                                      frame=self._frame, mag=r['mag'])
                    if self._repeat_disk:
                        out['recovery'] = recovery.repeat_plan(self._repeat_disk, self._disk)
                        self._repeat_disk = None
            elif ctl['detector']=='etd' and self._disk and math.dist(self._disk['pos'], pos) <= 1e-10:
                try:
                    out['radial'] = particle_size.radial_check(
                        self._disk['image'], self._disk['pitch'], image, r['pixel']*1e6)
                    self._repeat_disk = None
                except ValueError:
                    out['action'] = 'rescan'
        if m == 'lens_square.survey' and v and v['status']=='zoom':
            self._over = v
        if m == 'taper.estimate' and v and v['ready']:
            self._arrays.append(v.get('angle_rad'))
        if m == 'angle_policy.resolve':
            plan = self._pairs.record(v['current'], state, obs)
            out['recovery'] = plan
            if not plan['valid']:
                out['action'] = 'rescan'
                return
            # Keep the two detector estimates separate. A second detector
            # never gives a pillar two votes or replaces the physical check.
            det = ctl['detector']
            self._pillars = [row for (_,d),(row,_) in self._pairs.views.items() if d == det]
            v['decision'] = method_router.angle_policy.resolve(self._pillars, self._arrays)
            multiple = len({d for _,d in self._pairs.views}) > 1
            eligible = v['decision']['angle_rad'] and (not multiple or plan.get('consistent'))
            if 'boundary_angle_rad' in plan:
                if 'boundary_angle_rad' in obs:
                    plan.update(next_action='verify_boundary_source')
                    eligible = False
                else:
                    obs['boundary_angle_rad'] = plan['boundary_angle_rad']
            elif self._pairs.marks:
                eligible = False
            out['action'] = 'review' if eligible else 'rescan'
            if eligible and 'boundary_range_rad' in plan:
                lo, hi = plan['boundary_range_rad']
                a = v['decision']['angle_rad']
                if max(a/lo-1, 1-a/hi) > .10:
                    out['action'] = 'rescan'
                    plan.update(next_action='inspect_physical_boundaries')
