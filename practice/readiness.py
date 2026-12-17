"""Pre-answer evidence gate. A group prior is not an image-specific calibration."""
import math


def assess(top, decision, state):
    r = state['readouts']
    c = state['controls']
    loose, strict = decision['levels']
    width = min(strict['size_px'])
    shift = math.dist(strict['stage_um'], top[0]['stage_um'])
    split = math.dist(strict['stage_um'], loose['stage_um'])
    ratio = top[0]['rank_score'] / top[1]['rank_score'] if len(top) > 1 else None
    checks = {
        'distinct': top[0]['rank_score'] >= 16000 and (ratio is None or ratio >= 1.25),
        'size_margin': width >= 25,
        'stable_center': split <= .6 and shift <= 1.8,
        'working_distance': math.isclose(r['stage']['wd'],.03,abs_tol=1e-8)
            and math.isclose(r['focus'],r['stage']['wd'],abs_tol=1e-8),
        'scan': r['beam'] and not r['touchAlarm'] and not r['scan']['frozen']
            and c['detector']=='bse',
    }
    ready = all(checks.values()) and 'stage_um' in decision
    return {'recommendation': 'submit' if ready else 'inspect_again',
            'checks':checks,'width_px':width,'center_delta_um':round(shift,4),
            'threshold_delta_um':round(split,4),
            'rank_ratio':None if ratio is None else round(ratio,4),
            'reference_group':'19-30', 'group_prior':13/14 if ready else None}
