"""Replay held-out Q9 rejections and count archived feedback without storing answers.

Each question and practice run defines one specimen. Hide one scalar rejection,
then use the remaining same-run verdicts, including any later acceptance.
Results are retrospective logical checks and cannot predict first attempts.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import zipfile

if __package__:
    from .tolerance_intervals import bounds, deviation_range
else:
    from tolerance_intervals import bounds, deviation_range


MISS = 'value out of tolerance'
TOLERANCE = .10


def judge(estimate, evidence):
    """Certify a miss only if every surviving possible truth excludes this value."""
    try:
        possible = bounds(evidence, TOLERANCE)
        low, high = deviation_range(estimate, possible)
    except (ValueError, OverflowError):
        return dict(verdict='unknown', reason='insufficient_or_inconsistent_evidence')
    if not math.isfinite(high):
        return dict(verdict='unknown', reason='invalid_range')
    # bounds() keeps interval closures. Treat boundary ties conservatively.
    outside = low > TOLERANCE and not math.isclose(low, TOLERANCE, abs_tol=1e-12)
    return dict(verdict='confirmed_miss' if outside else 'unknown',
                relative_error_range=[round(low, 9), round(high, 9)])


def evaluate(records):
    """Reject duplicate attempt IDs. Count every distinct archived submission."""
    seen = set()
    counts = defaultdict(Counter)
    runs = defaultdict(dict)
    for row in records:
        q, run, attempt = row['q'], row['practice_run'], row['attempt']
        key = q, run, attempt
        if key in seen:
            raise ValueError('Duplicate question/run/attempt')
        seen.add(key)
        feedback = row['feedback']
        if row['accepted'] is not (feedback == 'correct'):
            raise ValueError('Feedback disagrees with acceptance flag')
        counts[q][feedback] += 1
        if q == 9 and feedback in ('correct', MISS):
            runs[run][attempt] = (row['answer_SI']['value'], feedback)

    cases = []
    for run, observations in sorted(runs.items()):
        for attempt, (value, feedback) in sorted(observations.items()):
            if feedback != MISS:
                continue
            other = [obs for n, obs in observations.items() if n != attempt]
            cases.append(dict(practice_run=run, held_out_attempt=attempt,
                              other_verdicts=len(other), **judge(value, other)))
    confirmed = sum(c['verdict']=='confirmed_miss' for c in cases)
    by_task = {}
    for q, feedback in sorted(counts.items()):
        total = sum(feedback.values())
        by_task[q] = dict(submissions=total, accepted=feedback['correct'],
                          rejected=total-feedback['correct'],
                          reasons={k:v for k,v in sorted(feedback.items()) if k != 'correct'})
    return dict(
        scope='Archived submissions only, including retries. Q1 has only two selected examples.',
        interpretation='Q9 retrospective leave-one-rejection-out. Remaining verdicts may be later and can be shared across folds. Unknown includes boundary ties. No independent ground truth or prospective accuracy.',
        submissions=len(seen), rejected=sum(t['rejected'] for t in by_task.values()),
        by_task=by_task,
        q9=dict(tolerance=TOLERANCE, rejected=len(cases),
                runs_with_rejections=len(set(c['practice_run'] for c in cases)),
                confirmed_miss=confirmed, unknown=len(cases)-confirmed, cases=cases))


def replay(archives):
    records = []
    sources = {}
    for path in archives:
        with zipfile.ZipFile(path) as z:
            rows = json.loads(z.read('submissions.json'))
        sources[Path(path).name] = len(rows)
        records.extend(rows)
    return dict(sources=sources, **evaluate(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='+')
    print(json.dumps(replay(parser.parse_args().archives), indent=2, allow_nan=False))
