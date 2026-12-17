"""Offline test of downloading fewer images on Q5 and Q8.

A panel-only step still requires confirmed instrument settings, elapsed frame,
and a usable readout. No changes to controls, calibration, timing or submission.
The four extra state GETs are candidates for reuse only when the returned wait
object includes the required fields. This is not a measurement of network speed.
"""
from pathlib import Path
import hashlib
import argparse
from zipfile import ZipFile
import json

if __package__:
    from .fast import FastPlanner, STOPS, panel_only
else:
    from fast import FastPlanner, STOPS, panel_only


def panel_after_wait(response):
    """None means to fetch fresh state or stop. Caller separately verifies the scan."""
    rr=response.get('readouts') or {}
    p=rr.get('panel') or {}
    if response.get('ok') is not True or response.get('live') or rr.get('beam') is not True:
        return None
    if rr.get('touchAlarm') is not False or (rr.get('scan') or {}).get('frozen') is not False:
        return None
    if not all(isinstance(p.get(k),str) and p[k].strip() for k in ('apMeta','scMeta')):
        return None
    return {k:p[k] for k in ('apMeta','scMeta')}


def replay(archive):
    runs=[]
    with ZipFile(archive) as z:
        rows={(r['n'],r['r'],r['frame']):r for r in json.loads(z.read('scans.json')) if r['n'] in (5,8)}
        frames={(f['q'],f['practice_run'],f['frame']):f for f in json.loads(z.read('frames.json'))}
        for q,r in sorted({i[:2] for i in rows}):
            equal,avoided,drop=True,0,0
            with FastPlanner(q,r) as full, FastPlanner(q,r) as lean:
                for i in range(STOPS[q][-1]):
                    row=rows[q,r,i]
                    f=frames[q,r,i]
                    png=z.read(f['file'])
                    if hashlib.sha256(png).hexdigest()!=f['sha256']:
                        raise ValueError('Image hash mismatch')
                    full.append(row,png)
                    if panel_only(row):
                        if f['charging']:
                            raise ValueError('Reassess charge before skipping image')
                        lean.append_panel(row)
                        avoided+=len(png)
                        drop+=1
                    else:
                        lean.append(row,png)
                    if i+1 in STOPS[q]:
                        base=full.plan()
                        equal &= base==lean.plan()
                        if 'hold' in base:
                            break
                runs.append(dict(q=q,run=r,skipped=drop,bytes_avoided=avoided,
                                 same_decisions=equal,proposed='pixel' in base))
    return dict(archive=Path(archive).name, runs=runs, skipped=sum(r['skipped'] for r in runs),
                saved_bytes=sum(r['bytes_avoided'] for r in runs),
                unchanged=sum(r['same_decisions'] for r in runs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives',nargs='+',type=Path)
    results=[replay(path) for path in p.parse_args().archives]
    print(json.dumps(dict(scope=__doc__,results=results),indent=2))
    if any(not d['runs'] or d['unchanged']!=len(d['runs']) for d in results):
        raise SystemExit(1)
