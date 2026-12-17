"""Map the public board to optimistic time ceilings. Offline, no authentication.

Save the public GET /v1/leaderboard?competition=sem-defect-hunt JSON locally.
Run python practice/score_target.py path/to/board.json --at <snapshot-ISO-time>.
No team names, run identifiers or raw player records are emitted.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .question_route import SLUGS
else:
    from question_route import SLUGS


def ceiling_s(points):
    """Assume perfect quality, no penalties, and account for score rounding."""
    if not 0 < points <= 1000:
        raise ValueError('Need a positive per-task score at most 1000')
    if points <= .005:
        return 600.
    return min(600., -900*math.log((points-.005)/1000))


def front(board, at):
    if board['competition']['slug'] != 'sem-defect-hunt':
        raise ValueError('Different leaderboard')
    podium = sorted(board['teams'], key=lambda x: -x['score'])[:3]
    target = podium[0]['score']
    best = []
    for n, slug in enumerate(SLUGS, 1):
        rows = [x for x in board['challenges']['hunt-'+slug]
                if x['team']==podium[0]['team'] and x['status']=='solved']
        if not rows:
            raise ValueError('Incomplete nine-task leader snapshot')
        s = max(x['score'] for x in rows)
        best.append(dict(q=n, id='hunt-'+slug, score=s, upper_s=round(ceiling_s(s), 4)))
    if abs(sum(x['score'] for x in best)-target)>.051:
        raise ValueError('Team total mismatch')
    at3 = 9000*math.exp(-3/900)
    return dict(as_of=at, url='https://virtual-sem-hackathon.bracara-photonics.com/v1/leaderboard?competition=sem-defect-hunt',
                top_three=[t['score'] for t in podium],
                minimum_correct_to_beat=int(target//1000)+1,
                leader_per_task=best,
                mean_ceiling_s=round(mean(ceiling_s(x['score']) for x in best), 4),
                perfect_at_3s=round(at3, 4), min_mean_quality_to_tie_at_3s=round(target/at3, 8),
                perfect_at_60s=round(9000*math.exp(-60/900), 4),
                limit='Upper bounds only. Clock excludes server engine wait. A team combines per-task best scores. At 3s assumes same scored time on every task and zero alarms.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved_board',type=Path)
    parser.add_argument('--at',required=True)
    args=parser.parse_args()
    print(json.dumps(front(json.loads(args.saved_board.read_text()),args.at),indent=2))
