"""Offline Q8 planner and prefix replay after the ten calibration frames.

From sem-defect-hunt run
python -B practice/validation/automatic8.py local/series/all

The caller owns calibration, freshness, scan health and current stage state.
The planner only suggests new views or a candidate in the final frame.
No hardware, network, account or automatic submission.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

if __package__:
    from . import quick8, speck8
else:
    import quick8, speck8


def _native(folder, row):
    path = (folder / row['image']).resolve()
    if path.parent != folder.resolve() or path.suffix != '.png':
        raise ValueError('Invalid image path')
    with Image.open(path) as image:
        if image.format != 'PNG' or image.size != (1024, 768):
            raise ValueError('Invalid native frame')
        return np.asarray(image)


def plan(frames, reader, *, pool=None):
    """Use one ordered prefix. For pool mode reader(i) must support concurrent calls."""
    n = len(frames)
    hold = dict(action='hold', submit=False)
    try:
        if (n not in (10, 12, 14) or
                any(row['n'] != 8 or row['r'] != frames[0]['r'] or row['frame'] != i
                    for i, row in enumerate(frames)) or
                any(row['tilt'] != 0 for row in frames[10:])):
            return hold
        if n == 14:
            a, b = frames[-2:]
            if (a['xy'] != b['xy'] or len(a['xy']) != 2 or
                    not all(math.isfinite(x) for x in a['xy']) or
                    not 0 < b['pitch'] < a['pitch'] < 1):
                return hold
        images = {}

        def get(i):
            if not 0 <= i < n:
                raise ValueError('Outside prefix')
            if i not in images:
                im = reader(i)
                if im.shape != (768, 1024) or im.dtype != np.uint16:
                    raise ValueError('Expected native frame')
                images[i] = im
            return images[i]

        if pool is None:
            main = quick8.plan(None, frames, reader=get)
        else:
            # Each index belongs to one read task. Workers doing image analysis
            # read from the completed, decision-local cache and never rescan.
            indices = (0, 5, 6, 7, 8, 9) if n == 10 else (n-2, n-1)
            list(pool.map(get, indices))
            main = quick8.plan(None, frames, reader=get, map_fn=pool.map)
        if n == 14 and 'pixel' in main:
            return dict(action='candidate', pixel=main['pixel'], submit=False)
        if n in (10, 12) and 'scans' in main:
            mode = ('survey' if n == 10 else
                    'one_row' if main['scans'][0]['mag'] == 8900 else 'standard')
            return dict(action='scan', route=mode, scans=main['scans'], submit=False)
        if n == 12 and 'hold' in main:
            surveys = {i:get(i) for i in (10, 11)}
            if pool is None:
                spot = speck8.propose(frames, surveys)
            else:
                # speck8.propose normally repeats quick8.plan to establish
                # that the primary held. This branch already has that hold
                # on the same native survey pair. Preserve all prefix guards.
                if any(t.get('mag') != 562 or t.get('det') != 'bse'
                       for t in frames[10:]):
                    return hold
                left, right = pool.map(lambda i:speck8.candidates(surveys[i],i), (10,11))
                spot = speck8.select(left+right)
            if spot['action'] == 'reimage':
                first = dict(frame=spot['frame'], pixel=spot['pixel'], mag=8900,
                             detector='etd', spot=1, dwell_us=2, brightness=-6,
                             contrast=34, hv=2000)
                return dict(action='scan', route='fallback', submit=False,
                            scans=[first, dict(mag=12500)])
    except (AttributeError, TypeError, KeyError, ValueError, IndexError, OSError):
        return hold
    return hold


def _frames(folder, number):
    with (folder/'trace.jsonl').open() as stream:
        for line in stream:
            if '"proposal"' in line or '"correct"' in line:
                return
            row = json.loads(line)
            if 'image' in row:
                if row.get('r') != number:
                    raise ValueError('Mixed archives')
                yield row


def replay(folder, number, *, pool=None):
    """Stop if archived commands differ. Never score a different acquisition path."""
    source = _frames(folder, number)
    frames = []
    start = perf_counter()
    row = dict(run=number, route=None, commands_matched=0, candidate=False)

    def finish(pixel=None):
        row.update(candidate=pixel is not None,
                   replay_ms=round(1000*(perf_counter()-start), 2))
        return row, pixel

    try:
        for _ in range(10):
            frames.append(next(source))
        for n in (10, 12, 14):
            result = plan(frames, lambda i: _native(folder, frames[i]), pool=pool)
            if n == 14:
                return finish(result.get('pixel'))
            if result['action'] != 'scan' or len(result['scans']) != 2:
                return finish()
            if n == 12:
                row['route'] = result['route']
            for cmd in result['scans']:
                actual = next(source)
                if actual['cmd'] != cmd:
                    return finish()
                row['commands_matched'] += 1
                frames.append(actual)
    except StopIteration:
        return finish()


def _first(folder):
    with (folder/'trace.jsonl').open() as stream:
        events = map(json.loads, stream)
        proposal = next(t['proposal'] for t in events if 'proposal' in t)
        verdict = next(t['correct'] for t in events if 'correct' in t)
    if proposal['try'] != 1 or type(verdict) is not bool:
        raise ValueError('Invalid first submission')
    return proposal, verdict


def audit(root):
    samples = [(n, root/f'q8r{n}') for n in range(17,21)]
    predictions = [replay(folder, n) for n, folder in samples]
    rows = []
    for (_, folder), (row, pixel) in zip(samples, predictions):
        submitted, verdict = _first(folder)
        same = pixel is not None and submitted['last'] == 13 and submitted.get('pixel') == pixel
        row.update(matches_first_submission=same, recorded_first_accepted=verdict)
        rows.append(row)
    return dict(
        scope='Post-batch prefix replay of four official practice runs. No additional trials.',
        limits='Uses recorded calibration. Local time includes native image decoding, excludes imports, acquisition, network and scoring. Agreement is with the submitted pixel. Exact truth is unavailable.',
        runs=rows, predicted=sum(r['candidate'] for r in rows),
        same_as_first=sum(r['matches_first_submission'] for r in rows),
        same_and_accepted=sum(r['matches_first_submission'] and
                              r['recorded_first_accepted'] for r in rows),
        median_replay_ms=round(median(r['replay_ms'] for r in rows), 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
