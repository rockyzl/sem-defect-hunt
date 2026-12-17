"""Decode one complete SEM1 frame from already received, ordered messages.

The caller isolates one session and supplies the expected scan counter,
confirmed settings in SI and instrument times in seconds. Use a strict
lower time bound at or after the last control change. No network access.
A None result requires the normal, separately verified full-frame path.
"""
import json
import math
import struct

import numpy as np


WIDTH, HEIGHT = 1024, 768
REQUIRED = frozenset(('mag hfw pixel dwell hv landing focus spot detector srot bsX bsY '
                      'stageX stageY wd tilt rot contrast brightness capture tv').split())


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _object(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError('Duplicate header field')
    return d


def _valid_settings(s):
    return (isinstance(s, dict) and REQUIRED <= s.keys()
            and isinstance(s['detector'], str) and bool(s['detector'])
            and type(s['capture']) is bool and type(s['tv']) is bool
            and all(_number(s[k]) for k in REQUIRED - {'capture', 'tv', 'detector'})
            and all(s[k] > 0 for k in ('mag', 'hfw', 'dwell', 'pixel'))
            and type(s.get('res', 1)) is int and s.get('res', 1) == 1
            and s.get('frame', '1024x768') == '1024x768'
            and all(type(v) in (str, bool) or _number(v) for v in s.values()))


def _parse(message):
    if not isinstance(message, bytes) or len(message) < 10 or message[:4] != b'SEM1':
        raise ValueError('Invalid binary message')
    size, = struct.unpack_from('<I', message, 4)
    if not 2 <= size <= 16384 or 8+size >= len(message):
        raise ValueError('Invalid header length')
    h = json.loads(message[8:8+size].decode('utf-8'), object_pairs_hook=_object)
    if not isinstance(h, dict):
        raise ValueError('Invalid header')
    for k in ('frame', 'row0', 'col0', 'rows', 'width', 'bits'):
        if type(h[k]) is not int:
            raise ValueError('Invalid integer field')
    expected = dict(fw=WIDTH, fh=HEIGHT, step=1, depth=16, bits=16, width=WIDTH, col0=0)
    if any(type(h.get(k,v)) is not int or h.get(k,v) != v for k,v in expected.items()):
        raise ValueError('Only native full-width 16-bit lines are supported')
    if not (0 <= h['row0'] < HEIGHT and 1 <= h['rows'] <= HEIGHT-h['row0']):
        raise ValueError('Row range outside the frame')
    if len(message) != 8+size+2*h['rows']*WIDTH:
        raise ValueError('Payload length mismatch')
    return h, np.frombuffer(message, dtype='<u2', offset=8+size).reshape(h['rows'], WIDTH)


def assemble_frame(messages, *, frame, settings, after, through, end_not_before):
    """Return read-only uint16 pixels, or None for fallback.

    Messages must span exactly rows 0..767 of one native scan. The inclusive
    end window [end_not_before, through] is supplied by the acquisition layer.
    Adjacent chunks can share a clock tick when emitted from one wait step.
    """
    try:
        if (type(frame) is not int or frame < 0 or not _valid_settings(settings)
                or not all(_number(x) for x in (after,end_not_before,through))
                or not 0 <= after < end_not_before <= through):
            return None
        settings = dict(settings)
        pixels = np.empty((HEIGHT, WIDTH), dtype=np.uint16)
        cursor, last, signature = 0, after, None
        for msg in messages:
            h, rows = _parse(msg)
            t, current = h['t'], h['settings']
            if (h['frame'] != frame or h['row0'] != cursor or not _number(t)
                    or not after < t <= through or t < last or not _valid_settings(current)):
                return None
            if signature is None:
                if any(k not in current or current[k] != v or
                       (type(current[k]) is bool) != (type(v) is bool)
                       for k,v in settings.items()):
                    return None
                signature = current
            elif current != signature or any((type(current[k]) is bool) != (type(v) is bool)
                                              for k,v in signature.items()):
                return None
            pixels[cursor:cursor+h['rows']] = rows
            cursor += h['rows']
            last = t
        if cursor != HEIGHT or last < end_not_before:
            return None
        pixels.setflags(write=False)
        return pixels
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError, OSError, EOFError):
        return None


def frame_or_fetch(messages, fetch_verified, **expected):
    """Call the supplied verified-image fallback exactly once on stream failure."""
    frame = assemble_frame(messages, **expected)
    return fetch_verified() if frame is None else frame


def _mock_chunks(image, frame, settings, start, end):
    """Encode a recorded native image into 29-row test packets."""
    for r in range(0, HEIGHT, 29):
        block = image[r:r+29]
        fraction = (r + len(block))/HEIGHT
        t = end if fraction == 1 else start + fraction*(end-start)
        h = dict(frame=frame,row0=r,col0=0,rows=len(block),width=WIDTH,
                 bits=16,t=t,settings=settings)
        header = json.dumps(h, allow_nan=False).encode()
        yield b'SEM1' + struct.pack('<I',len(header)) + header + block.astype('<u2',copy=False).tobytes()


def benchmark(archive, repeats=10):
    """Measure assembly only, using mock packets from archived detector images."""
    import hashlib
    from io import BytesIO
    from pathlib import Path
    from time import perf_counter_ns
    from zipfile import ZipFile
    from PIL import Image

    rows, timings = [], []
    with ZipFile(archive) as z:
        final = {}
        for item in json.loads(z.read('frames.json')):
            q, run = item['q'], item['practice_run']
            if q in (4,5,8) and item['frame'] > final.get((q,run),{}).get('frame',-1):
                final[q,run] = item
        if [q for q,run in sorted(final)] != [4]*3+[5]*3+[8]*3:
            raise ValueError('Expected three specimens for each task')
        for (q,run), f in sorted(final.items()):
            raw = z.read(f['file'])
            if hashlib.sha256(raw).hexdigest() != f['sha256']:
                raise ValueError('Damaged archive')
            with Image.open(BytesIO(raw)) as im:
                a = np.asarray(im)
            if a.shape != (HEIGHT, WIDTH) or a.dtype != np.uint16:
                raise ValueError('Expected a native image')
            c = f['controls']
            s = {k:c[k] for k in REQUIRED if k in c}
            s.update(hfw=f['pitch_m']*WIDTH, pixel=f['pitch_m'], landing=c['hv'],
                     capture=False, tv=False)
            end = f['t_sim_s']
            start = end - HEIGHT*WIDTH*c['dwell']
            packets = list(_mock_chunks(a, f['scan_frame'], s, start, end))
            for _ in range(repeats):
                t0 = perf_counter_ns()
                b = assemble_frame(packets,frame=f['scan_frame'],settings=s,after=start,
                                   through=end,end_not_before=end)
                timings.append((perf_counter_ns()-t0)/1e6)
                if b is None or b.dtype != a.dtype or not np.array_equal(a,b):
                    raise ValueError('Image mismatch')
            rows.append(dict(q=q,run=run,frame=f['frame'],chunks=len(packets),exact=True))
    return dict(scope='Offline SEM1 mock reconstruction of archived final images. Simulated headers and timing. No live WebSocket or network latency measurement. Excludes encoding and equality check.',
                archive=Path(archive).name,frames=len(rows),exact=len(rows),repeats=repeats,
                median_ms=round(float(np.median(timings)),4),
                p95_ms=round(float(np.percentile(timings,95)),4),runs=rows)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=benchmark.__doc__)
    p.add_argument('archive')
    print(json.dumps(benchmark(p.parse_args().archive),indent=2,allow_nan=False))
