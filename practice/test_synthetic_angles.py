import json
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import synthetic_angles as pilot
else:
    import synthetic_angles as pilot


class SyntheticAngles(unittest.TestCase):
    def test_matched_designs(self):
        cases = list(pilot.designs())
        self.assertEqual(len(cases), 48)
        self.assertEqual(cases, list(pilot.designs()))
        for original, stress in zip(cases[::2], cases[1::2]):
            self.assertEqual(original, dict(stress, differential_shift_nm=0.))
            self.assertTrue(6 <= abs(stress["differential_shift_nm"]) <= 14)

    def test_noise_is_reproducible_and_paired(self):
        original, stress = list(pilot.designs())[:2]
        a, b = (pilot.render(original, i) for i in range(2))
        c, d = (pilot.render(stress, i) for i in range(2))
        np.testing.assert_array_equal(a, pilot.render(original, 0))
        np.testing.assert_allclose(a - b, c - d, atol=1e-10)
        self.assertGreater(np.std(a - b), 1.)
        self.assertGreater(np.std(a - c), 1.)

    def test_counts_include_abstention_and_stable_errors(self):
        rows = [dict(angle_rad=.1, sample=pair) for pair in
                [(None, .104), (.1, .101), (.13, .131), (.06, .15), (None, None)]]
        self.assertEqual(pilot.counts(rows, "sample"),
                         dict(frames=10, answered=7, passed=3, failed=4, abstained=3,
                              answered_pairs=3, stable_pairs=2, stable_wrong_pairs=1))

    def test_small_end_to_end_run(self):
        cases = list(pilot.designs())[:2]
        with patch.object(pilot, "designs", return_value=cases):
            report = pilot.benchmark()
        json.dumps(report, allow_nan=False)
        for method in pilot.METHODS:
            counts = report["summary"]["all"][method]
            self.assertEqual(counts["frames"], 4)
            self.assertEqual(counts["passed"] + counts["failed"] + counts["abstained"], 4)
            self.assertGreater(counts["answered"], 0)


if __name__ == "__main__":
    unittest.main()
