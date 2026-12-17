"""Reuse the two alignment panel strings from a single verified wait.

One WaitPanel per serial instrument lane. After confirmed control changes,
call token = guard.begin(full_get_state), then guard.take(token, wait_reply)
only on that request's response. Invalidate on any other write, restart or
session change. None means fetch current state or stop. Do not bypass scan,
budget, image or answer checks. This guard cannot authenticate response origin.
The caller must bind requests to their own lane and never relabel cached data.
"""
from math import isfinite
import re

NUM = r'[0-9]{1,6}(?:\.[0-9]{1,6})?'
TEXT = {
    'apMeta': re.compile(r'Wobble image swing ≈ '+NUM+r' px · aim for 0 \(no sideways motion\)'),
    'scMeta': re.compile(r'Image shift on stigmating ≈ '+NUM+r' px per modulation · aim for 0'),
}
ALIGN = ('apX','apY','scX','scY')
GEOMETRY = ('mag','stageX','stageY','tilt','hv','focus','wd','dwell','spot')


def _number(x):
    return type(x) in (float, int) and abs(x) < 1e20 and isfinite(x)


def _snapshot(state):
    rr, controls, run = state['readouts'], state['controls'], state['run']
    scan = rr['scan']
    t, period, frame = rr['t'], rr['frameTime'], scan['frame']
    writes, attempts = run['actions_used'], run['attempts_used']
    if not (rr['beam'] is True and rr['touchAlarm'] is False and
            rr['charging'] is False and scan['frozen'] is False and
            _number(t) and t >= 0 and _number(period) and 0 < period < 60 and
            all(type(v) is int and v >= 0 for v in (frame,writes,attempts))):
        return None
    if not (isinstance(controls, dict) and
            all(_number(controls[k]) for k in GEOMETRY+ALIGN) and
            all(abs(controls[k])<=1 for k in ALIGN) and
            controls['res']=='1024x768' and controls['detector'] in ('bse','etd') and
            controls['mag']==rr['mag']==630 and
            all(_number(v) or type(v) in (bool,str) for v in controls.values())):
        return None
    # Snapshot scalar settings by value, including type to distinguish 0 and False.
    signature = {k:(type(v),v) for k,v in controls.items()}
    return t, frame, (signature, period, writes, attempts)


class WaitPanel:
    """Never share one instance across concurrent streams."""
    def __init__(self):
        self.invalidate()

    def invalidate(self):
        self._pending = None

    def begin(self, before):
        """Require the post-control full state, including controls and run."""
        self.invalidate()
        try:
            snapshot = _snapshot(before)
        except (TypeError, KeyError, ValueError):
            return None
        if snapshot is None:
            return None
        token = object()
        self._pending = token, snapshot
        return token

    def take(self, token, response):
        """Return a fresh copy of only scMeta and apMeta, or None on ambiguity."""
        pending = self._pending
        self.invalidate()
        if pending is None or token is not pending[0]:
            return None
        t0, f0, sig0 = pending[1]
        try:
            if not (response['ok'] is True and response.get('live',False) is False
                    and type(response['frames']) is int and response['frames']>0):
                return None
            current = _snapshot(response)
            if current is None:
                return None
            t, frame, sig = current
            if not (_number(response['t']) and t==response['t'] and sig==sig0 and
                    frame>f0 and t-t0>=sig[1]):
                return None
            panel = response['readouts']['panel']
            if all(type(panel[k]) is str and pattern.fullmatch(panel[k])
                   for k,pattern in TEXT.items()):
                return {k:panel[k] for k in TEXT}
        except (TypeError,KeyError,ValueError):
            pass
        return None
