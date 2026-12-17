"""No archive, instrument, or historical answers needed."""
import json
import unittest
import numpy as np

if __package__:
    from .shadow_bandit import Shadow, contexts, replay
else:
    from shadow_bandit import Shadow, contexts, replay


def fixture():
    reviews, submissions, runs = [], [], []
    for i in [2, 1]:
        key = dict(q=9, practice_run=i)
        obs = [dict(frame=j, site=j, ridges=.1234567, falloff=.1234567) for j in (0, 1)]
        details = dict(observations=obs, array_angles=[None], decision=dict(method='ridges'))
        reviews.append(dict(key, frame=1, kind='policy', details=details))
        submissions.append(dict(key, frame=1, attempt=1, accepted=False, answer_SI='secret'))
        runs.append(dict(key, policy_first_method='ridges', policy_first_followed=True))
    return reviews, submissions, runs


class ShadowTests(unittest.TestCase):
    def test_chronology_and_no_future_feedback(self):
        data = fixture()
        result = replay(*data)
        events = result['events']
        self.assertEqual([e['practice_run'] for e in events], [1, 2])
        self.assertEqual([e['recommended'] for e in events], ['ridges', 'falloff'])
        data[1][0]['accepted'] = True
        data[1].append(dict(data[1][-1], attempt=2, accepted=True))
        self.assertEqual([e['recommended'] for e in replay(*data)['events']], ['ridges', 'falloff'])
        for value in ('secret', '1234567', 'answer_SI', 'stageX'):
            self.assertNotIn(value, json.dumps(result))

    def test_selected_update_only(self):
        model = Shadow()
        d = fixture()[0][0]['details']
        d['array_angles'] = [.1, .1]
        x = contexts(d, 1)
        self.assertEqual(set(x), {'ridges', 'falloff', 'array'})
        model.update('falloff', x, True)
        np.testing.assert_array_equal(model.b['falloff'], x['falloff'])
        for arm in ('ridges', 'array'):
            np.testing.assert_array_equal(model.A[arm], np.eye(3))
            np.testing.assert_array_equal(model.b[arm], np.zeros(3))
        d['observations'][1]['site'] = 0
        self.assertEqual(list(contexts(d, 1)), ['array'])

    def test_fail_closed(self):
        for mutate in (lambda r, s, u: r[0]['details']['observations'][0].update(frame=2),
                       lambda r, s, u: r[0]['details'].pop('array_angles'),
                       lambda r, s, u: r[0].update(frame=2),
                       lambda r, s, u: r.append(r[0]),
                       lambda r, s, u: s.pop(),
                       lambda r, s, u: s[0].update(accepted=1),
                       lambda r, s, u: u[0].update(policy_first_followed=False)):
            data = fixture()
            mutate(*data)
            with self.assertRaises(ValueError):
                replay(*data)


if __name__ == '__main__':
    unittest.main()
