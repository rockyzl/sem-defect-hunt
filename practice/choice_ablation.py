"""Offline Q9 method-choice sensitivity on exactly three logged first attempts.

python practice/choice_ablation.py ../SEM_Five_Task_Evidence.zip

A, B, C label the three rounds chronologically. Each permutation starts with
a fresh learner. Only ABC respects history. Other orders stress-test choices,
and no replay estimates the reward of a method that was not used.
"""
import argparse
from itertools import permutations
import json
import zipfile

if __package__:
    from .shadow_bandit import Shadow, contexts, replay
else:
    from shadow_bandit import Shadow, contexts, replay


def compare(reviews, submissions, runs):
    """Reuse the original first-attempt joins, features and logged-action checks."""
    events = replay(reviews, submissions, runs)['events']
    if len(events) != 3:
        raise ValueError('Expected exactly three Q9 first attempts')
    records = dict(zip('ABC', events))
    features = {}
    for name, event in records.items():
        snapshot = next(row for row in reviews if row['q'] == 9 and row['kind'] == 'policy'
                        and row['practice_run'] == event['practice_run']
                        and row['frame'] == event['frame'])
        features[name] = contexts(snapshot['details'], event['frame'])

    def reordered(order):
        model, choices = Shadow(), {}
        for name in order:
            x = features[name]
            choices[name] = model.recommend(x)
            event = records[name]
            model.update(event['chosen'], x, bool(event['observed_reward']))
        # Always align by original round, even for e.g. BCA.
        return {name: choices[name] for name in records}

    frozen, rounds = Shadow(), {}
    for name, event in records.items():
        x = features[name]
        # Compare the same support (capped at three) and consistency features
        # lexicographically, with the same stable arm order for ties.
        rule = max(x, key=lambda arm: tuple(x[arm][1:]))
        rounds[name] = dict(eligible=list(x), logged_choice=event['chosen'],
                            linucb=event['recommended'], frozen=frozen.recommend(x),
                            support_then_consistency=rule)
    return dict(rounds=rounds, linucb_by_order={''.join(p): reordered(p)
                                               for p in permutations(records)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    with zipfile.ZipFile(parser.parse_args().archive) as z:
        report = compare(*(json.loads(z.read(f'{name}.json'))
                           for name in ('reviews', 'submissions', 'runs')))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
