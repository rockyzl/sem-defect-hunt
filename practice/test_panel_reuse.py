"""Offline wait guard tests with controlled request envelopes."""
import unittest

if __package__:
    from .validation.panel_reuse import WaitPanel
else:
    from validation.panel_reuse import WaitPanel


def packet(after):
    panel = dict(apMeta='Wobble image swing ≈ 47.2 px · aim for 0 (no sideways motion)',
                 scMeta='Image shift on stigmating ≈ 1.8 px per modulation · aim for 0')
    t = 7.55 if after else 5.7
    return dict(t=t,ok=True,frames=37,
                controls=dict(scX=.45,scY=0,apX=.45,apY=0,mag=630,stageX=-.0006,
                              stageY=.0006,tilt=0,hv=3200,focus=.03,wd=.03,
                              dwell=3e-6,spot=3,detector='bse',res='1024x768'),
                run=dict(actions_used=9,attempts_used=0),
                readouts=dict(beam=True,charging=False,touchAlarm=False,mag=630,
                              t=t,frameTime=1.82483,panel=panel,
                              scan=dict(frozen=False,frame=9 if after else 7)))


class PanelReuse(unittest.TestCase):
    def test_single_use_copy(self):
        g=WaitPanel()
        k=g.begin(packet(False))
        reply=packet(True)
        p=g.take(k,reply)
        self.assertEqual(p,reply['readouts']['panel'])
        self.assertIsNot(p,reply['readouts']['panel'])
        self.assertIsNone(g.take(k,reply))

    def test_lost_provenance(self):
        g,h=WaitPanel(),WaitPanel()
        k=g.begin(packet(False))
        foreign=h.begin(packet(False))
        self.assertIsNone(h.take(k,packet(True)))
        self.assertIsNone(h.take(foreign,packet(True)))
        g.invalidate()
        self.assertIsNone(g.take(k,packet(True)))
        for before in [None,{},packet(False)['readouts']]:
            self.assertIsNone(g.take(g.begin(before),packet(True)))

    def test_fallback_on_changed_or_invalid_evidence(self):
        g=WaitPanel()
        for path,value in [('live',True),('frames',0),('ok',1),('t',False),
                ('controls.apX',.4),('controls.tilt',False),('run.actions_used',10),
                ('readouts.scan.frame',7),('readouts.scan.frozen',True),('readouts.beam',False),
                ('readouts.charging',True),('readouts.touchAlarm',True),('readouts.t',float('nan')),
                ('readouts.panel.scMeta',''),('readouts.panel.apMeta','bad 0.0 px'),
                ('readouts.panel.scMeta','NaN'),('readouts.panel',None)]:
            with self.subTest(path=path):
                w=packet(True)
                p=w
                *keys,key=path.split('.')
                for k in keys:
                    p=p[k]
                p[key]=value
                self.assertIsNone(g.take(g.begin(packet(False)),w))

    def test_clock_advance_must_cover_frame(self):
        g=WaitPanel()
        w=packet(True)
        w['t']=w['readouts']['t']=6.
        self.assertIsNone(g.take(g.begin(packet(False)),w))
