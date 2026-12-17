import unittest
if __package__:
    from .validation import lean_capture as logic
else:
    from validation import lean_capture as logic


class PanelChecks(unittest.TestCase):
    def test_only_known_sweeps(self):
        r=dict(n=5,frame=2,mag=630,tilt=0,cmd=dict(tilt_deg=0,scX=.45,scY=0,apX=.45,apY=0))
        self.assertTrue(logic.panel_only(r))
        self.assertTrue(logic.panel_only(dict(r,n=8)))
        for change in [dict(n=4),dict(frame=3),dict(tilt=30),dict(cmd={}),dict(mag=100)]:
            self.assertFalse(logic.panel_only(dict(r,**change)))
        with logic.FastPlanner(5,2) as p:
            with self.assertRaises(ValueError):
                p.append_panel(dict(r,r=2))

    def test_only_clean_wait(self):
        pp=dict(scMeta='A',apMeta='B')
        rr=dict(beam=True,touchAlarm=False,panel=pp,scan=dict(frozen=False))
        self.assertEqual(logic.panel_after_wait(dict(ok=True,readouts=rr)),pp)
        for info in [{},dict(rr,beam=False),dict(rr,touchAlarm=True),dict(rr,panel={'scMeta':'A'})]:
            self.assertIsNone(logic.panel_after_wait(dict(ok=True,readouts=info)))
        self.assertIsNone(logic.panel_after_wait(dict(ok=True,readouts=rr,live=True)))
