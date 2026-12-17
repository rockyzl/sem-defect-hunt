"""Rehearse two detector views and one charge warning on a synthetic particle."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from .competition_agent import CompetitionAgent
else:
    from competition_agent import CompetitionAgent


def fixture():
    return dict(id='hunt-particle-size', title='Particle diameter',
                brief='Measure the diameter of a loose particle in metres.',
                answer='measure', answer_format=dict(type='measure', fields=[dict(name='value', unit='SI')],
                        tolerance=.04, tolerance_unit='relative'),
                budget=dict(time=600, dose=None, actions=150, attempts=1),
                timing='wall', restart=False, tries=0, attempts_left=1, status='available',
                session=None, locked=['autoFocus','autoStig'],
                scoring=dict(custom=False, base=1000, t_ref=900, alarm_penalty=50, dose_ref=None),
                start=dict(controls=dict(tilt=.1,rot=1,srot=0,bsX=0,bsY=0,res='512x384',detector='etd')))


def run():
    description = fixture()
    agent = CompetitionAgent(description)
    agent.bind(description['id'], 'demo')
    pitch = .127 / (5000 * 1024)
    y, x = np.ogrid[:768,:1024]
    distance = np.hypot(x-516, y-380)
    radius = 100.
    events = []
    for i, (det, charged) in enumerate([('bse',False),('etd',True),('etd',False)],1):
        c = dict(mag=5000, detector=det, res='1024x768', stageX=0, stageY=0,
                 rot=0, tilt=0, srot=0, bsX=0, bsY=0)
        r = dict(mag=5000, pixel=pitch, beam=True, touchAlarm=False, focus=.03,
                 charging=charged, scan=dict(frame=2*i, frozen=False),
                 stage=dict(x=0, y=0, rot=0, tilt=0, wd=.03))
        state = dict(controls=c, readouts=r, run=dict(time_used=10*i, actions_used=i,
                     attempts_used=0, timing='wall'))
        mask = distance <= radius
        if det=='etd':
            mask &= distance > radius-14
        img = 4200 + 40000*gaussian_filter(mask.astype(float),1.4)
        img += np.random.default_rng(i).normal(0,240,size=img.shape)
        out = agent.observe('demo',img.astype(np.uint16),state,fresh=True,
                            observations=dict(visible=True, sharp=True))
        events.append(dict(detector=det, charging=charged, action=out['action'],
                    next_check=out.get('next_check'), candidate_SI=out['candidate_SI'],
                    submit=out['submit']))
    truth = 2 * radius * pitch
    estimate = events[-1]['candidate_SI']
    error = None if not estimate else abs(estimate['value']/truth-1)
    return dict(scope='Synthetic detail views, simulated observations and timing. No server.',
                id=agent.cid, diameter_m=truth, relative_error=error, events=events)


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
