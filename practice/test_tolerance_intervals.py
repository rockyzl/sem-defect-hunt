import unittest
if __package__:
    from .tolerance_intervals import bounds, deviation_range
else:
    from tolerance_intervals import bounds, deviation_range


class Tolerance(unittest.TestCase):
    def test_relative_to_truth(self):
        self.assertEqual(bounds([(90, 'correct')], .2), [(75., 112.5)])
        self.assertAlmostEqual(deviation_range(90, [(75., 112.5)])[1], .2)
        self.assertEqual(deviation_range(90, [(75., 112.5)])[0], 0.)

    def test_rejections_either_side(self):
        r = bounds([(72, 'value out of tolerance'), (120, 'value out of tolerance'),
                    (90, 'correct')], .2)
        self.assertEqual(r, [(90., 100.)])
        self.assertAlmostEqual(deviation_range(72, r)[0], .2)
        self.assertAlmostEqual(deviation_range(120, r)[1], 1/3)

    def test_invalid_data(self):
        for records in ([], [(1,'target not sharp')], [(float('nan'),'correct')],
                        [(1,'correct'),(1,'value out of tolerance')]):
            with self.assertRaises(ValueError):
                bounds(records, .1)
        with self.assertRaises(ValueError):
            bounds([(1,'correct')], 1)
