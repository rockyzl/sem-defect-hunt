import math
import unittest
if __package__:
    from . import score_target as target
else:
    import score_target as target


class TestScoreTarget(unittest.TestCase):
    def test_bounds(self):
        for t in (0, 1, 3, 60, 599):
            score = round(1000*math.exp(-t/900),2)
            self.assertGreaterEqual(target.ceiling_s(score)+1e-8,t)
        for bad in (-1, 0, 1001):
            with self.assertRaises(ValueError):
                target.ceiling_s(bad)

    def test_select_team_not_individual_best(self):
        e = dict(team='T',score=995,status='solved')
        board=dict(competition=dict(slug='sem-defect-hunt'),teams=[dict(team='T',score=9*995)],
                   challenges={'hunt-'+slug:[dict(e,team='OTHER',score=998),e,dict(e,score=890)]
                               for slug in target.SLUGS})
        r=target.front(board,'today')
        self.assertEqual(r['minimum_correct_to_beat'],9)
        self.assertEqual(r['leader_per_task'][0]['score'],995)
        self.assertNotIn('OTHER', str(r))
        board['teams'][0]['score']-=1
        with self.assertRaises(ValueError):
            target.front(board,'today')
