"""Translate a visual operator's explicit action. No image input or target detector."""
import math

REFERENCE = dict(tilt=0, rot=0, srot=0, wd=.03, focus=.03, bsX=0, bsY=0,
                 stigX=0, stigY=0, hv=15000, brightness=-5, contrast=40,
                 detector='bse', spot=8, dwell=3e-6, res='1024x768')
RANGES = {'mag': (100,500000), 'x':(-600,600), 'y':(-600,600), 'spot':(1,10),
          'dwell_us':(.1,10), 'focus_mm':(1.5,40), 'brightness':(-50,50),
          'contrast':(0,100)}


def bounded(x, lo, hi):
    if type(x) not in (float,int) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError('Invalid control')
    return x


def coordinate(state, uv):
    c,r=state['controls'],state['readouts']
    if (any(abs(c[k])>1e-10 for k in ('srot','rot','tilt','bsX','bsY'))
            or c['res']!='1024x768' or abs(r['stage']['rot'])>1e-10
            or abs(r['stage']['tilt'])>1e-10):
        raise ValueError('Uncalibrated orientation')
    if type(uv)!=list or len(uv)!=2:
        raise ValueError('Expected a pixel pair')
    pitch=bounded(r['pixel'],1e-12,1e-4)
    return {key:bounded((r['stage'][axis]+(mid-bounded(val,0,mid*2-1))*pitch)*1e6,
                        -600,600)*1e-6
            for key,axis,mid,val in zip(('stageX','stageY'),'xy',(512,384),uv)}


def translate(cmd, history):
    if not isinstance(cmd,dict) or cmd.get('action') not in ('scan','submit'):
        raise ValueError('Expected scan or submit')
    if cmd['action']=='submit':
        if set(cmd)=={'action','pixel'}:
            v=coordinate(history[-1],cmd['pixel'])
            return dict(x=v['stageX'],y=v['stageY'])
        if set(cmd)=={'action','x','y'}:
            return {k:bounded(cmd[k],-600,600)*1e-6 for k in 'xy'}
        raise ValueError('Expected current pixel or stage coordinates')
    if set(cmd)-set(RANGES)-{'action','reference','detector','pixel','frame'}:
        raise ValueError('Unknown field')
    if type(cmd.get('reference',False))!=bool:
        raise ValueError('Invalid preset')
    v=REFERENCE.copy() if cmd.get('reference') else {}
    if 'pixel' in cmd:
        f=cmd.get('frame',len(history)-1)
        if type(f)!=int or not 0<=f<len(history) or set(cmd)&{'x','y'}:
            raise ValueError('Invalid frame')
        v.update(coordinate(history[f],cmd['pixel']))
    elif 'frame' in cmd:
        raise ValueError('Missing pixel')
    if 'detector' in cmd:
        if cmd['detector'] not in ('bse','etd','inlens','lvd'):
            raise ValueError('Unknown detector')
        v['detector']=cmd['detector']
    for key,limits in RANGES.items():
        if key in cmd:
            value=bounded(cmd[key],*limits)
            name,scale={'x':('stageX',1e-6),'y':('stageY',1e-6),
                        'focus_mm':('focus',1e-3),'dwell_us':('dwell',1e-6)}.get(key,(key,1))
            v[name]=value*scale
    return v
