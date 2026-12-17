"""Audit stored challenge metadata and first answers. Offline, no instrument access."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .question_route import SLUGS, resolve
else:
    from question_route import SLUGS, resolve

# Units for measure.value are specified in the brief. The generic field says SI.
TASKS = dict(zip(('hunt-' + name for name in SLUGS), (
    ('xy', 2e-6), ('m', .04), ('xy', 1.5e-6), ('xy', .6e-6), ('xy', .6e-6),
    ('xy', 3e-6), ('m', .03), ('xy', .45e-6), ('rad', .10))))
BUDGET = dict(time=600, dose=None, actions=150, attempts=1)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(c):
    """Check the 2026 event profile. Return a summary without coordinates or sessions."""
    cid = c['id']
    require(cid in TASKS, 'not a known scoring challenge')
    q = resolve(cid)['q']
    require(q and all(resolve(c[k])['q'] == q for k in ('title', 'brief')),
            'inconsistent or unclear task')
    unit, tol = TASKS[cid]
    locate = unit == 'xy'
    kind = 'locate' if locate else 'measure'
    a = c['answer_format']
    fields = [(f['name'], f['unit']) for f in a['fields']]
    expected = [('x', 'm'), ('y', 'm')] if locate else [('value', 'SI')]
    require(c['answer'] == kind == a['type'] and fields == expected, 'answer format changed')
    require(a['tolerance'] == tol and a['tolerance_unit'] == ('m' if locate else 'relative'),
            'tolerance changed')
    if locate:
        require(all(t in a['accepted_when'] for t in ('field of view', '15 px', 'sharp')),
                'locate image requirements changed')
    else:
        require(('radians' if unit == 'rad' else 'metres') in c['brief'], 'verify SI units')
    require(c['budget'] == BUDGET and c['restart'] is False and c['timing'] == 'wall',
            'run rules changed')
    require(c['status'] == 'available' and c['attempts_left'] == 1 and c['tries'] == 0
            and c['session'] is None, 'not an unused available description')
    scoring = c['scoring']
    require(scoring['custom'] is False and scoring['base'] == 1000 and scoring['t_ref'] == 900
            and scoring['alarm_penalty'] == 50 and scoring['dose_ref'] is None, 'score changed')
    require({'autoFocus', 'autoStig'}.issubset(c['locked']), 'review automatic controls')
    ctl = c['start']['controls']
    require(ctl['detector'] in ('bse','etd','inlens','lvd') and
            ctl['res'] in ('1024x768','512x384'), 'review starting scan')
    adjust = [k for k in ('tilt','rot','srot','bsX','bsY') if ctl[k] != 0]
    if ctl['res'] != '1024x768':
        adjust.append('res')
    return dict(id=cid, local_q=q, accepted_fields=[k for k, _ in fields],
                output_unit='m' if locate else unit, tolerance=tol, tolerance_unit=a['tolerance_unit'],
                detector=ctl['detector'], scan=ctl['res'], review_before_standard_frame=adjust)


def room_for_answer(seconds, actions, attempts=0, reserve=0):
    """Necessary budget check only. Live use would need server run.time_used and a margin."""
    return (type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0 and
            type(reserve) in (float, int) and math.isfinite(reserve) and reserve >= 0 and
            seconds + reserve < BUDGET['time'] and type(actions) is int and
            0 <= actions < BUDGET['actions'] and type(attempts) is int and attempts == 0)


def estimate(seconds, fraction_of_tolerance, alarms=0):
    """Counterfactual score for an on-time, first, otherwise accepted submission only."""
    require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0
                for x in (fraction_of_tolerance, seconds)), 'invalid time or normalized error')
    require(type(alarms) is int and alarms >= 0, 'invalid alarms')
    if fraction_of_tolerance > 1 or seconds >= BUDGET['time']:
        return 0.
    return max(0., 1000*(1-.5*fraction_of_tolerance)*math.exp(-seconds/900)-50*alarms)


def audit(path):
    rows = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith('/formal-description.json'):
                continue
            row = check(json.loads(archive.read(name)))
            cid = row['id']
            require(cid not in rows, 'duplicate id')
            p = json.loads(archive.read(name.replace('formal-description', 'practice-description')))
            require(p['id'] == 'try-' + cid and p['budget'] == dict(time=1200, dose=None,
                    actions=420, attempts=3) and p['restart'] is True, 'practice mismatch')
            cp = p['start']['controls']
            row['practice_detector_differs'] = cp['detector'] != row['detector']
            row['practice_resolution_differs'] = cp['res'] != row['scan']
            rows[cid] = row
    require(rows.keys() == TASKS.keys(), 'incomplete roster')
    batches = {}
    for batch in ('first-try', 'five-task'):
        records = Path(__file__).resolve().parents[1] / 'results' / (batch + '.json')
        runs = json.loads(records.read_text(encoding='utf8'))['runs']
        fits = [room_for_answer(r['first_client_s'], r['first_actions_before_answer']) for r in runs]
        batches[batch] = dict(n=len(runs), within_client_proxy=sum(fits),
            first_accepted=sum(r['first_accepted'] for r in runs),
            max_actions_including_answer=max(r['first_actions_before_answer']+1 for r in runs),
            max_client_s=max(r['first_client_s'] for r in runs))
    return dict(scope='Pre-start metadata only. No formal images, execution or earned scores.',
        source='Stored 2026-12-16 challenge descriptions', timing='wall', budget=BUDGET,
        restart=False, id_title_brief_agree=len(rows), tasks=[rows[c] for c in TASKS],
        practice_only='Client elapsed to first verdict is a proxy, not run.time_used. No retries counted.',
        practice_checks=batches,
        hypothetical_60s_no_alarms=[dict(error_fraction=f, points=round(estimate(60,f),2))
                                   for f in (0,.5,1,1.01)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2, allow_nan=False))
