import unittest
import live_controls as lc


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.history = [dict(controls=lc.REFERENCE.copy(), readouts=dict(pixel=1e-6,
                        stage=dict(x=0, y=0, rot=0, tilt=0)))]

    def test_submit(self):
        result=lc.translate(dict(action='submit',pixel=[500,400]),self.history)
        self.assertAlmostEqual(result['x'],12e-6)
        self.assertAlmostEqual(result['y'],-16e-6)

    def test_no_guess(self):
        for cmd in (dict(action='submit'),dict(action='submit',pixel=[1024,0]),
                    dict(action='scan',x=602),dict(action='scan',y=float('nan')),
                    dict(action='scan',pixel=[0,0],frame=-1),dict(action='start')):
            with self.assertRaises(ValueError):
                lc.translate(cmd,self.history)
        self.history[0]['controls']['tilt']=.01
        with self.assertRaises(ValueError):
            lc.translate(dict(action='submit',pixel=[511,384]),self.history)

    def test_scan(self):
        result=lc.translate(dict(action='scan',mag=1200,pixel=[512,384],dwell_us=3),self.history)
        self.assertEqual(result,dict(stageX=0,stageY=0,mag=1200,dwell=3e-6))
