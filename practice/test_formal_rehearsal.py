import unittest
if __package__:
    from .formal_rehearsal import check, room_for_answer, estimate
else:
    from formal_rehearsal import check, room_for_answer, estimate


if __package__:
    from .demo_competition import fixture as example, run
else:
    from demo_competition import fixture as example, run


class Rehearsal(unittest.TestCase):
    def test_two_detector_demo(self):
        report = run()
        self.assertLess(report['relative_error'], .04)
        self.assertEqual([e['action'] for e in report['events']],
                         ['inspect_again','rescan','review_candidate'])
        self.assertTrue(all(not e['submit'] for e in report['events']))
        self.assertTrue(all(e['candidate_SI'] is None for e in report['events'][:2]))

    def test_no_number_needed(self):
        result = check(example())
        self.assertEqual(result['local_q'], 2)
        self.assertEqual(result['review_before_standard_frame'], ['tilt','rot','res'])
        self.assertNotIn('session', result)

    def test_inconsistent_metadata(self):
        for changes in (dict(id='Q2'), dict(id='try-hunt-particle-size'), dict(title='Loose particle'),
                        dict(answer='locate'), dict(timing='simulated'), dict(tries=1), dict(restart=True),
                        dict(status='locked'), dict(brief='Measure the loose particle diameter in degrees.')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(dict(example(), **changes))
        data = example()
        data['answer_format']['tolerance'] = .4
        with self.assertRaises(ValueError):
            check(data)

    def test_single_submission_and_clock(self):
        self.assertTrue(room_for_answer(599,149))
        for args in [(600,0), (590,0,0,10), (1,150), (1,1,1), (1,-1), (float('nan'),0)]:
            self.assertFalse(room_for_answer(*args))

    def test_score(self):
        self.assertEqual(estimate(0,0), 1000)
        self.assertAlmostEqual(estimate(60,0), 935.507, places=3)
        self.assertEqual(estimate(0,1,1), 450)
        self.assertEqual(estimate(60,1.001), 0)
        self.assertEqual(estimate(600,.2), 0)
        with self.assertRaises(ValueError):
            estimate(10,-.1)
