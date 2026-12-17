"""Synthetic metalens scenes only, without historical coordinates or images."""
import json
import unittest

import numpy as np

if __package__:
    from .lens_square import survey, measure
else:
    from lens_square import survey, measure


def scene(q, mag=100, *, origin=(0., 0.), shape=(20, 20), extra=False):
    rng = np.random.default_rng(219)
    a = rng.normal(12000, 1800, (768,1024))
    if mag == 100:
        y,x = np.ogrid[:768,:1024]
        a[(x-500)**2 + (y-378)**2 < 144**2] += 16000
        a[260:310, 720:770] += 40000  # brighter external square
        u,v = 456, 408
    else:
        a += 16000
        u,v = 512, 384
    sign = 1 if q == 7 else -1
    w,h = shape
    a[v-h//2:v+h//2,u-w//2:u+w//2] += sign*11000
    if extra:
        a[310:330, 530:550] += sign*11000
    x,y = [k*1e-6 for k in origin]
    c = dict(res='1024x768', mag=mag, detector='bse', tilt=0, rot=0,
             bsX=0, bsY=0, srot=0, stageX=x, stageY=y)
    r = dict(stage=dict(x=x, y=y, tilt=0,rot=0), beam=True, charging=False,
             touchAlarm=False, mag=mag, pixel=.127/(mag*1024), scan=dict(frozen=False))
    return a.clip(0,65535).astype(np.uint16), dict(controls=c, readouts=r)


class LensSquare(unittest.TestCase):
    def test_two_scales_both_tasks(self):
        for q,mag in ((6,650),(7,2300)):
            with self.subTest(q=q):
                s = survey(*scene(q),q)
                self.assertEqual(s['status'], 'zoom')
                np.testing.assert_allclose(s['image_xy'], [456,408], atol=1)
                np.testing.assert_allclose(s['stage_um'], np.array([56,-24])*1270/1024,
                                           atol=1.3)
                np.testing.assert_allclose([s['zoom']['stageX'], s['zoom']['stageY']],
                                           np.array(s['stage_um'])*1e-6)
                side = int(mag/5)
                detail = scene(q, mag, origin=s['stage_um'], shape=(side,side))
                check = measure(*detail, s)
                self.assertEqual(check['status'], 'review')
                np.testing.assert_allclose(check['axes_px'], [side,side], atol=2)
                self.assertAlmostEqual(check['side_um'], 20*1270/1024, delta=.4)
                np.testing.assert_allclose(check['stage_um'], s['stage_um'], atol=.25)
                json.dumps([s,check],allow_nan=False)

    def test_distractors_and_ambiguity(self):
        for q in (6,7):
            with self.subTest(q=q):
                wrong = survey(*scene(q), 13-q)
                self.assertEqual(wrong['reason'], 'no_square')
                self.assertNotIn('zoom', wrong)
                self.assertEqual(survey(*scene(q, extra=True), q)['reason'], 'ambiguous')
        a,r = scene(6)
        a.fill(4000)
        self.assertEqual(survey(a,r,6)['reason'], 'no_complete_lens')

    def test_wrong_geometry_and_dark_rows(self):
        for key,value in [('tilt',.2), ('rot',.1), ('bsX',1e-6), ('detector','etd'),
                          ('stageX',1e-6), ('stageY',float('nan'))]:
            a,r = scene(7)
            r['controls'][key] = value
            with self.assertRaises(ValueError):
                survey(a,r,7)
        a,r = scene(7)
        for key,value in [('pixel',float('inf')), ('pixel',10), ('charging',True),
                          ('scan',None), ('beam',False)]:
            with self.assertRaises(ValueError):
                survey(a,dict(r,readouts=dict(r['readouts'],**{key:value})),7)
        a[30] = 0
        with self.assertRaises(ValueError):
            survey(a,r,7)

    def test_unreliable_detail_has_no_proposal(self):
        s = survey(*scene(7),7)
        for detail in (scene(7,2000,origin=s['stage_um'],shape=(400,340)),
                       scene(7,2000,origin=s['stage_um'],shape=(0,0)),
                       scene(6,2000,origin=s['stage_um'],shape=(400,400)),
                       scene(7,2000,origin=(0,0),shape=(400,400))):
            result = measure(*detail,s)
            self.assertEqual(result['status'],'inspect_again')
            self.assertNotIn('side_um',result)
            self.assertNotIn('stage_um',result)
        with self.assertRaises(ValueError):
            measure(*scene(7),s)
        with self.assertRaises(ValueError):
            measure(*scene(7,2300),dict(s,side_um=float('nan')))


if __name__ == '__main__':
    unittest.main()
