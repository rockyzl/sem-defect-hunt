"""Synthetic ablations with deliberately order-sensitive actions."""
from itertools import permutations
import json
import unittest

if __package__:
    from .choice_ablation import compare
else:
    from choice_ablation import compare


def fixture():
    reviews, submissions, runs = [], [], []
    for run in (3009, 1009, 2009):
        key = dict(q=9, practice_run=run)
        obs = [dict(site=i, frame=i, ridges=.1234567, falloff=.1234567) for i in range(3)]
        details = dict(observations=obs, array_angles=[None], decision=dict(method='ridges'))
        reviews.append(dict(key, frame=2, kind='policy', details=details))
        submissions.append(dict(key, frame=2, attempt=1, accepted=False, answer_SI='private'))
        runs.append(dict(key, policy_first_method='ridges', policy_first_followed=True))
    return reviews, submissions, runs


class ChoiceAblation(unittest.TestCase):
    def test_update_and_order_can_change_choices(self):
        result = compare(*fixture())
        rounds, orders = result['rounds'], result['linucb_by_order']
        self.assertEqual(set(orders), {''.join(p) for p in permutations('ABC')})
        self.assertEqual({name: row['linucb'] for name, row in rounds.items()}, orders['ABC'])
        self.assertTrue(all(r['frozen'] == r['logged_choice'] == 'ridges' for r in rounds.values()))
        for order, choices in orders.items():
            self.assertEqual(choices[order[0]], 'ridges')
            self.assertEqual([choices[n] for n in order[1:]], ['falloff', 'falloff'])

    def test_support_before_consistency(self):
        data = fixture()
        for row in data[0]:
            obs = row['details']['observations']
            if row['practice_run'] == 1009:
                obs[-1].update(ridges=None, falloff=.14)
            else:
                obs[-1]['ridges'] = .14
        rounds = compare(*data)['rounds']
        self.assertTrue(all(r['support_then_consistency'] == 'falloff' for r in rounds.values()))

    def test_no_later_attempts_private_data_or_unverified_choices(self):
        data = fixture()
        result = compare(*data)
        data[1].append(dict(data[1][0], attempt=2, accepted=True))
        self.assertEqual(compare(*data), result)
        for private in ('1009', '2009', '3009', '1234567', 'private', 'frame', 'reward', 'answer'):
            self.assertNotIn(private, json.dumps(result))
        data[2][-1]['policy_first_followed'] = False
        with self.assertRaises(ValueError):
            compare(*data)
        with self.assertRaises(ValueError):
            compare(*(rows[:2] for rows in fixture()))


if __name__ == '__main__':
    unittest.main()
