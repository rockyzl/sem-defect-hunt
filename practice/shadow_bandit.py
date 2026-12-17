"""Offline Q9 prequential replay. No connection to dispatch or instrument control.

python practice/shadow_bandit.py ../SEM_Five_Task_Evidence.zip
The archive's policy snapshot is the time boundary for its aggregate array
readings. Individual pillar observations also carry their own frame IDs.
"""
import argparse
import json
import math
from statistics import median
import zipfile

import numpy as np

ARMS = ('ridges', 'falloff', 'array')


def require(ok):
    if not ok:
        raise ValueError('Missing, inconsistent or future Q9 evidence')


def contexts(details, frame):
    """Fixed features only. One median per physical pillar, no answer values."""
    groups = {a: {} for a in ARMS}
    seen = set()
    for obs in details['observations']:
        f, site = obs['frame'], obs['site']
        require(type(f) is int and 0 <= f <= frame and f not in seen)
        require(type(site) in (str, int) and site != '')
        seen.add(f)
        for arm in ('ridges', 'falloff'):
            v = obs[arm]
            if v is not None:
                groups[arm].setdefault(site, []).append(v)
    for i, v in enumerate(details['array_angles']):
        if v is not None:
            groups['array'][i] = [v]
    out = {}
    for arm, readings in groups.items():
        require(all(type(v) in (float, int) and 0 < v < math.pi/2
                    for values in readings.values() for v in values))
        values = [median(v) for v in readings.values()]
        n = len(values)
        # Two corroborating pillars or array views are required to be available.
        if n >= 2:
            center = median(values)
            spread = max(abs(v / center - 1) for v in values)
            out[arm] = np.array([1., min(n, 3)/3, max(0., 1 - spread)])
    return out


class Shadow:
    """Disjoint LinUCB with unit ridge penalty and exploration coefficient."""
    def __init__(self):
        self.A = {a: np.eye(3) for a in ARMS}
        self.b = {a: np.zeros(3) for a in ARMS}

    def recommend(self, x):
        def score(arm):
            inv_x = np.linalg.solve(self.A[arm], x[arm])
            return self.b[arm] @ inv_x + math.sqrt(x[arm] @ inv_x)
        return max(x, key=score, default=None)

    def update(self, arm, x, accepted):
        require(arm in x and type(accepted) is bool)
        self.A[arm] += np.outer(x[arm], x[arm])
        self.b[arm] += int(accepted) * x[arm]


def replay(reviews, submissions, runs):
    """Run IDs record chronological practice order in this fixed archive."""
    try:
        def filtered(rows):
            return [r for r in rows if r['q'] == 9]
        def unique(rows):
            result = {}
            for row in rows:
                run = row['practice_run']
                require(type(run) is int and run > 0 and run not in result)
                result[run] = row
            return result
        first = unique(r for r in filtered(submissions) if r['attempt'] == 1)
        actual = unique(filtered(runs))
        require(first and first.keys() == actual.keys())
        snapshots = filtered(reviews)
        learner, log = Shadow(), []
        for run in sorted(first):
            sub = first[run]
            frame = sub['frame']
            require(type(frame) is int and frame >= 0)
            matching = [r for r in snapshots if r['practice_run'] == run
                        and r['kind'] == 'policy' and r['frame'] == frame]
            require(len(matching) == 1)
            details = matching[0]['details']
            x = contexts(details, frame)
            proposed = learner.recommend(x)
            # Reveal logged choice and reward only after the shadow decision.
            chosen = details['decision']['method']
            require(actual[run]['policy_first_followed'] is True
                    and actual[run]['policy_first_method'] == chosen)
            learner.update(chosen, x, sub['accepted'])
            log.append(dict(practice_run=run, frame=frame, eligible=list(x),
                            recommended=proposed, chosen=chosen,
                            observed_reward=int(sub['accepted'])))
        return dict(scope='offline Q9 first attempts only', algorithm='disjoint LinUCB',
                    alpha=1, ridge=1, order='ascending practice_run',
                    features=['bias', 'capped support / 3', '1 - clipped maximum relative deviation'],
                    limitation='Reward belongs only to the logged choice. No counterfactual evaluation.',
                    events=log)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Incomplete Q9 archive') from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    with zipfile.ZipFile(parser.parse_args().archive) as archive:
        report = replay(*(json.loads(archive.read(name + '.json'))
                          for name in ('reviews', 'submissions', 'runs')))
    print(json.dumps(report, indent=2, allow_nan=False))
