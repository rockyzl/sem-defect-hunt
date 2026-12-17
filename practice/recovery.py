"""Offline follow-up plans for particle charging and ambiguous pillar edges.

No acquisition or answer action. Distances use metres in the stage frame.
The thresholds here are proposed review rules, not competition requirements.
"""
import math
from statistics import median

if __package__:
    from . import angle_policy, diameter_check
else:
    import angle_policy, diameter_check


def _position(state):
    stage = state['readouts']['stage']
    return stage['x'], stage['y']


def clean_detail(obs):
    return all(obs.get(k) is True for k in ('visible', 'sharp'))


def charge_plan(disk, state):
    """The only image accepted here is a previously validated BSE detail."""
    ctl = state['controls']
    if (disk is None or ctl.get('detector') != 'etd'
            or not math.dist(_position(state), disk['pos']) <= 1e-10):
        return dict(next_action='acquire_clean_bse_after_clear')
    report = diameter_check.check(disk['image'], disk['pitch'], detector='bse',
                                  charging=False, etd_charging=True)
    return dict(next_action=report['next_action'], prior=report,
                reference_frame=disk['frame'], reference_mag=disk['mag'],
                reduce_dwell=True)


def repeat_plan(old, new):
    """A repeated BSE is a consistency test. Still require a clean ETD."""
    if not old or math.dist(old['pos'], new['pos']) > 1e-10 or old['mag'] != new['mag']:
        return dict(next_action='acquire_clean_etd_same_position', matched=False)
    def assess(disk):
        return diameter_check.check(disk['image'], disk['pitch'],
                                    detector='bse', charging=False)
    a, b = assess(old), assess(new)
    result = dict(matched=True, next_action='recheck_focus_and_particle_edge',
                  prior_status=a['status'], repeat_status=b['status'])
    if all(item['status']=='hold_for_review' for item in (a,b)):
        gap = abs(b['diameter_um']/a['diameter_um']-1)
        result['repeat_gap'] = gap
        if gap <= .02:
            result['next_action'] = 'acquire_clean_etd_same_position'
    return result


class PillarPairs:
    """One current view per site and detector, anchored by stage and site ID.

    Only use after the router verifies level scans and zero beam shift. A
    second detector tests sensitivity to contrast, not absolute correctness.
    """
    def __init__(self):
        self.positions = {}
        self.views = {}
        self.frames = set()
        self.marks = {}

    def record(self, row, state, obs):
        ctl, r = state['controls'], state['readouts']
        frame, det = r['scan']['frame'], ctl['detector']
        site = row['site']
        if (not clean_detail(obs) or obs.get('test_array') is not True
                or obs.get('outer_edge_resolved') is not True):
            return dict(next_action='verify_array_and_outer_edge', valid=False)
        if (det not in ('inlens','etd') or frame in self.frames or r['charging'] is not False
                or any(ctl[k] != 0 for k in ('bsX','bsY','tilt','rot','srot'))):
            return dict(next_action='verify_fresh_level_view', valid=False)
        pos = _position(state)
        if any((key == site and math.dist(pos,p) > 1e-8) or
               (key != site and math.dist(pos,p) < 2.5e-7)
               for key,p in self.positions.items()):
            return dict(next_action='resolve_physical_site_conflict', valid=False)
        self.positions.setdefault(site, pos)
        self.frames.add(frame)
        self.views[site,det] = (dict(row), frame)
        # Optional human or visual marks collected before reading the fits.
        # Store physical distances at that frame's calibration. A new view
        # always invalidates an old mark for the same site and detector.
        self.marks.pop((site,det), None)
        if 'blind_radii_px' in obs:
            radii, err = obs['blind_radii_px'], obs.get('edge_error_px')
            if (not isinstance(radii,(list,tuple)) or len(radii)!=2 or
                    any(type(x) not in (float,int) or not 0 < x <= 384 for x in (*radii,err))):
                return dict(valid=False, next_action='remeasure_top_and_base')
            pitch = r['pixel']*1e6
            self.marks[site,det] = ((radii[1]-radii[0])*pitch, max(err,.5)*pitch)
        plan = self.plan(site)
        if plan.get('consistent') and self.marks:
            plan.update(self.boundary())
        return plan

    def boundary(self):
        # Each paired site contributes once. If both detector views were
        # marked, both uncertainty intervals still constrain the result.
        values, edges = [], []
        for s in self.positions:
            if not all((s,d) in self.views for d in ('etd','inlens')):
                continue
            marks = [self.marks[s,d] for d in ('etd','inlens') if (s,d) in self.marks]
            if not marks:
                continue
            values.append(median([math.atan2(abs(x),.6) for x,_ in marks]))
            edges.extend(marks)
        if len(values)<2:
            return dict(next_action='mark_another_pillar')
        result = dict(next_action='remeasure_top_and_base')
        if not (all(x>2*err for x,err in edges) or all(x< -2*err for x,err in edges)):
            return result
        center = median(values)
        lo = min(math.atan2(abs(x)-2*err,.6) for x,err in edges)
        hi = max(math.atan2(abs(x)+2*err,.6) for x,err in edges)
        worst = max(center/lo-1, 1-center/hi)
        result.update(marked_sites=len(values), boundary_range_rad=(lo,hi), worst_change=worst)
        if worst <= .10:
            result.update(boundary_angle_rad=center, next_action='inspect_physical_boundaries')
        return result

    def plan(self, current):
        paired = [k for k in self.positions if all((k,d) in self.views
                                                   for d in ('inlens','etd'))]
        result = dict(valid=True, paired_sites=len(paired), distinct_sites=len(self.positions))
        if len(paired) < 2:
            others = [k for k in self.positions if k != current]
            for site in [current, *others]:
                for det in ('etd','inlens'):
                    if (site,det) not in self.views:
                        return dict(result, next_action='same_pillar_other_detector',
                                    target_site=site, detector=det)
            return dict(result, next_action='identify_distinct_pillar')
        comparisons = {}
        angles = []
        for det in ('inlens','etd'):
            d = angle_policy.resolve([self.views[s,det][0] for s in paired])
            comparisons[det] = d['sites']
            if d['angle_rad'] is None:
                return dict(result, next_action='resolve_detector_edges', problem=det)
            for method in ('ridges','falloff'):
                item = d['sites'].get(method)
                if not item or item['sites'] < 2:
                    return dict(result, next_action='resolve_detector_edges', problem=det)
                angles.append(item['angle_rad'])
        # Check each pair as well as aggregate trends. Opposite errors can
        # cancel when comparing medians only.
        gaps = []
        for s in paired:
            for method in ('ridges','falloff'):
                x,y = (self.views[s,d][0][method] for d in ('inlens','etd'))
                if x is None or y is None:
                    return dict(result, next_action='resolve_detector_edges', target_site=s)
                gaps.append(max(x,y)/min(x,y)-1)
        gap = max(max(gaps), max(angles)/min(angles)-1)
        result.update(max_gap=gap, comparisons=comparisons)
        if gap > .05:
            return dict(result, next_action='inspect_physical_boundaries')
        return dict(result, next_action='verify_independent_boundary_angle', consistent=True)
