import unittest

if __package__:
    from .angle_policy import resolve
else:
    from angle_policy import resolve


def obs(site, ridges=None, falloff=None):
    return dict(site=site, ridges=ridges, falloff=falloff)


class Rules(unittest.TestCase):
    def test_sites_not_frames(self):
        a = [obs(0, .07)] * 5
        self.assertIsNone(resolve(a)['angle_rad'])
        self.assertAlmostEqual(resolve(a + [obs(1, .08)])['angle_rad'], .075)

    def test_conflicts(self):
        self.assertIsNone(resolve([obs(0, .07), obs(1, .09)])['angle_rad'])
        self.assertIsNone(resolve([obs(0, .07, .1), obs(1, .071, .1)])['angle_rad'])

    def test_order(self):
        self.assertEqual(resolve([obs(0,.09,.091),obs(1,.09,.092)])['method'], 'ridges')
        self.assertEqual(resolve([obs(0,None,.1),obs(1,.091,.102)])['method'], 'falloff')
        self.assertEqual(resolve([], [.18, .19])['method'], 'array')
        self.assertIsNone(resolve([], [.18, .22])['angle_rad'])
        self.assertIsNone(resolve([], [None, .19])['angle_rad'])

    def test_bad_input(self):
        for item in (obs('', .05), obs(1, float('nan')), obs(1, None, -1), obs(2, True)):
            with self.assertRaises(ValueError):
                resolve([item])
