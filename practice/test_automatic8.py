import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .validation import automatic8 as a
else:
    from validation import automatic8 as a


class AutomaticEight(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(n=8, r=1, frame=i, tilt=0, det='bse', mag=562)
                     for i in range(14)]
        for f, mag in zip(self.rows[12:], (8900,12500)):
            f.update(xy=[3.,4.], pitch=125/mag, mag=mag, det='etd')
        self.image = np.zeros((768,1024),dtype=np.uint16)

    def test_primary_wins(self):
        scans = [dict(mag=5650),dict(mag=6950)]
        with patch.object(a.quick8,'plan',return_value=dict(scans=scans)), \
                patch.object(a.speck8,'propose') as fallback:
            result = a.plan(self.rows[:12],None)
            self.assertEqual(result['route'],'standard')
            self.assertNotIn('pixel',result)
            self.assertFalse(result['submit'])
            fallback.assert_not_called()

    def test_only_reimage_after_hold(self):
        called = []
        spot = dict(action='reimage',frame=11,pixel=[200,200])
        with patch.object(a.quick8,'plan',return_value=dict(hold='low')), \
                patch.object(a.speck8,'propose',return_value=spot):
            result = a.plan(self.rows[:12],lambda i:called.append(i) or self.image)
            self.assertEqual(called,[10,11])
            self.assertEqual(result['route'],'fallback')
            self.assertEqual([s['mag'] for s in result['scans']],[8900,12500])
            self.assertNotIn('pixel',result)
            self.assertFalse(result['submit'])
            for n in (10,13,14):
                self.assertEqual(a.plan(self.rows[:n],None)['action'],'hold')

    def test_conflicting_scans_or_missing_frame(self):
        def blocked(i):
            self.fail('Prefix must be rejected before image read.')
        for i,k,v in [(10,'r',2),(11,'tilt',3),(13,'pitch',float('nan')),
                      (12,'xy',[1.,2.]),(13,'frame',10)]:
            frames=self.rows.copy()
            frames[i]=dict(frames[i],**{k:v})
            self.assertEqual(a.plan(frames,blocked)['action'],'hold')

    def test_details_required(self):
        with patch.object(a.quick8,'plan',return_value={'pixel':[400,401]}):
            self.assertEqual(a.plan(self.rows[:12],None)['action'],'hold')
            result=a.plan(self.rows,None)
            self.assertEqual(result['action'],'candidate')
            self.assertFalse(result['submit'])

    def test_stop_on_different_command(self):
        source=iter(self.rows[:10]+[dict(cmd={'mag':100})]+self.rows[11:])
        with patch.object(a,'_frames',return_value=source), \
                patch.object(a,'plan',return_value=dict(action='scan',scans=[{'mag':562},{}])):
            row, pixel=a.replay(None,1)
            self.assertEqual(row['commands_matched'],0)
            self.assertIsNone(pixel)
            self.assertEqual(next(source)['frame'],11)

    def test_grade_after_all_predictions(self):
        calls=[]
        def predict(_,r):
            calls.append(r)
            return dict(candidate=True,replay_ms=20),[22,21]
        def grade(_):
            self.assertEqual(calls,[17,18,19,20])
            return {'pixel':[22,21],'last':13},True
        with patch.object(a,'replay',side_effect=predict),patch.object(a,'_first',side_effect=grade):
            report=a.audit(Path('.'))
            self.assertEqual(report['same_and_accepted'],4)
            self.assertNotIn('[22, 21]',json.dumps(report))
