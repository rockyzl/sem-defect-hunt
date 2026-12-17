"""Synthetic verdicts for conservative retrospective checks."""
import json
import unittest

if __package__:
    from .offline_judge import MISS, evaluate, judge
else:
    from offline_judge import MISS, evaluate, judge


def row(run, attempt, value, feedback=MISS, q=9):
    return dict(q=q, practice_run=run, attempt=attempt, feedback=feedback,
                accepted=feedback=='correct', answer_SI=dict(value=value))


class OfflineJudge(unittest.TestCase):
    def test_only_certify_strict_separation(self):
        hit = [(90., 'correct')]
        self.assertEqual(judge(111.,hit)['verdict'], 'confirmed_miss')
        self.assertEqual(judge(110.,hit)['verdict'], 'unknown')
        self.assertEqual(judge(98.,hit)['verdict'], 'unknown')
        self.assertEqual(judge(1.,[])['verdict'], 'unknown')
        self.assertEqual(judge(1.,hit+[(90.,MISS)])['verdict'], 'unknown')

    def test_remove_one_verdict_and_isolate_runs(self):
        rows = [row(1,1,98.), row(1,2,111.), row(1,3,90.,'correct'),
                row(2,1,900.), row(2,2,900.,'correct',q=7)]
        report = evaluate(rows)
        cases = report['q9']['cases']
        self.assertEqual([r['other_verdicts'] for r in cases],[2,2,0])
        self.assertEqual([r['verdict'] for r in cases],['unknown','confirmed_miss','unknown'])
        self.assertEqual(report['q9']['confirmed_miss'],1)
        self.assertEqual(report['q9']['unknown'],2)
        self.assertNotIn('answer_SI',json.dumps(report,allow_nan=False))

    def test_duplicate_or_inconsistent_archive(self):
        item = row(3,1,12.)
        with self.assertRaises(ValueError):
            evaluate([item,item])
        with self.assertRaises(ValueError):
            evaluate([dict(item,accepted=True)])

    def test_preserve_failure_reasons(self):
        bad = 'target not sharp'
        records = [row(2,1,None,bad,4),row(2,2,None,bad,4),row(2,3,None,'correct',4)]
        result = evaluate(records)
        self.assertEqual(result['rejected'],2)
        self.assertEqual(result['by_task'][4]['reasons'],{bad:2})
        self.assertEqual(result['q9']['cases'],[])


if __name__ == '__main__':
    unittest.main()
