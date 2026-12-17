"""Q9 standard-prefix guard and feature parity tests without private data."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

if __package__:
    from .validation import fast_angle as f
else:
    from validation import fast_angle as f


class FastAngle(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.folder = self.root / 'q9r1'
        self.folder.mkdir()
        self.pool = ThreadPoolExecutor(2)
        self.addCleanup(self.pool.shutdown)
        self.rows = []
        for i in range(6):
            det = f.read9.DETS[i%2]
            mag = (128000,145000,135000)[i//2]
            row = dict(n=9,r=1,frame=i+12,det=det,mag=mag,tilt=0,image=f'f{i}.png')
            self.rows.append(row)
            contrast,brightness = f.profile9.SETTINGS[det]
            c = dict(detector=det,mag=mag,res='1024x768',hv=1500,spot=1,dwell=1.2e-6,
                     tilt=0,rot=0,srot=0,bsX=0,bsY=0,stigX=0,stigY=0,
                     stageX=(i//2)*1e-6,stageY=0,focus=.03,wd=.03,
                     contrast=contrast,brightness=brightness)
            rr = dict(beam=True,charging=False,touchAlarm=False,mag=mag,pixel=1e-9,
                      scan=dict(frozen=False,frame=22+i))
            (self.folder/f'f{i}.json').write_text(json.dumps(dict(controls=c,readouts=rr)))
            (self.folder/f'f{i}.png').touch()
        self.trace = self.folder/'trace.jsonl'
        self.trace.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))

    def test_limit(self):
        with self.trace.open('a') as trace:
            trace.write('unreadable data past F17')
        self.assertEqual(len(f._inputs(self.folder,1)),6)
        self.assertIn('hold',f.inspect(self.root,1,self.pool))  # Empty PNG

    def test_guard(self):
        path=self.folder/'f3.json'
        original = path.read_text()
        for section,k,v in [('readouts','charging',True), ('controls','stageX',0),
                            ('controls','tilt',.1), ('controls','stigX',.2),
                            ('controls','spot',2), ('readouts','scan',dict(frame=22,frozen=False))]:
            state=json.loads(original)
            state[section][k]=v
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                f._inputs(self.folder,1)

    def test_incomplete(self):
        self.trace.write_text(json.dumps(self.rows[0])+'\n')
        with self.assertRaises(ValueError):
            f._inputs(self.folder,1)
        self.assertFalse(f.inspect(self.root,1,self.pool)['submit'])

    def test_native_features(self):
        y,x = np.ogrid[:768,:1024]
        r = np.hypot(x-512,y-384)
        band = (1+np.tanh((r-140)/5))*(1-np.tanh((r-205)/5))
        a = np.asarray((70+24*band)*257,dtype=np.uint16)
        path=self.folder/'f0.png'
        Image.fromarray(a).save(path)
        info,mass,transition,narrow=f._frame((path,1e-9,self.rows[0]))
        ref=f.read9.measure(a,1e-9*1e6)
        self.assertEqual({k:info[k] for k in ref},ref)
        self.assertIsNotNone(mass)
        self.assertEqual(mass,f.profile9.integrate(a,1.))
        self.assertIsNotNone(transition)
        self.assertEqual(transition,f.angle_failure.transitions(a,1.))
        baseline=f.narrow9.profile(a,1.)
        np.testing.assert_array_equal(narrow[0],baseline[0])
        self.assertEqual(narrow[1:],baseline[1:])
