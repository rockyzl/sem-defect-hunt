"""In-process image planner for a single Q4, Q5 or Q8 specimen.

Use one FastPlanner per specimen in a with block. Append chronological scan
metadata and the original PNG bytes, then call plan() at a decision point.
No network, answer history, instrument control or submission.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image

if __package__:
    from . import quick4, quick5, quick8, score4
else:
    import quick4, quick5, quick8, score4


STOPS = {4: (9, 10, 11), 5: (10, 12), 8: (10, 12, 14)}
FIELDS = ('n', 'r', 'frame', 'cmd', 'mag', 'xy', 'pitch', 'det', 'focus', 'tilt')


def panel_only(row):
    if row.get('n') not in (5,8) or row.get('frame') not in (2,3,4):
        return False
    x,y=[(.45,0),(0,.45),(-.45,0)][row['frame']-2]
    return (row.get('mag')==630 and row.get('tilt')==0 and
            row.get('cmd')==dict(tilt_deg=0,scX=x,scY=y,apX=x,apY=y))


def decode(raw):
    with Image.open(BytesIO(raw), formats=['PNG']) as im:
        if im.size != (1024, 768):
            raise ValueError('Expected a full SEM frame')
        a = np.asarray(im)
    if a.dtype != np.uint16 or a.ndim != 2 or not np.ptp(a):
        raise ValueError('Expected nonconstant native 16-bit grayscale')
    return a


class FastPlanner:
    def __init__(self, q, run, workers=4):
        if q not in STOPS:
            raise ValueError('Only Q4, Q5 and Q8 are supported')
        self.q, self.run = q, run
        self.rows, self._raw = [], []
        self._images, self._peaks, self._gaps = {}, {}, {}
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._pool.shutdown(wait=True)
        self._pool = None
        self._raw.clear()
        self._images.clear()
        self._peaks.clear()
        self._gaps.clear()
        self.rows.clear()

    def append(self, row, png):
        if self._pool is None or len(self.rows) >= STOPS[self.q][-1]:
            raise ValueError('Inactive planner or unexpected extra frame')
        if (row['n'], row['r'], row['frame']) != (self.q, self.run, len(self.rows)):
            raise ValueError('Frame outside this specimen or out of sequence')
        if not isinstance(png, bytes) or not png.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Expected native PNG bytes')
        self.rows.append({k: deepcopy(row[k]) for k in FIELDS})
        self._raw.append(png)

    def append_panel(self, row):
        """Only for the three un-tilted calibration steps. Retain frame numbering."""
        if (self._pool is None or not panel_only(row) or
                (row['n'],row['r'],row['frame'])!=(self.q,self.run,len(self.rows))):
            raise ValueError('This step requires native pixels or a valid survey prefix')
        self.rows.append({k:deepcopy(row[k]) for k in FIELDS})
        self._raw.append(None)

    def _decode(self, indices):
        todo = [i for i in indices if i not in self._images]
        if any(self._raw[i] is None for i in todo):
            raise ValueError("Missing native frame")
        if todo:
            images = self._pool.map(decode, (self._raw[i] for i in todo))
            self._images.update(zip(todo, images))

    def _q4_image(self, row):
        i = row['frame']
        self._decode([i])
        a = self._images[i].astype(float)
        if a.max() > 255:
            a /= 256
        return a

    def survey_candidates(self, rows):
        todo = [t for t in rows if t['frame'] not in self._peaks]
        def measure(row):
            return row['frame'], score4.candidates(self._q4_image(row), row)
        if todo:
            self._decode([t['frame'] for t in todo])
            self._peaks.update(self._pool.map(measure, todo))
        return [self._peaks[t['frame']] for t in rows]

    def corner_images(self, rows):
        self._decode([t['frame'] for t in rows])
        return list(self._pool.map(self._q4_image, rows))

    def wire_gaps(self, row):
        i = row['frame']
        if i not in self._gaps:
            self._gaps[i] = quick4.find_gaps(self._q4_image(row), row)
        return self._gaps[i]

    def plan(self):
        n = len(self.rows)
        if n not in STOPS[self.q]:
            return dict(hold='Unexpected frame count for this decision')
        try:
            if self.q == 4:
                return quick4.plan(None, self.rows, cache=self)
            if self.q == 5:
                self._decode((0, 1, 5, 6, 7, 8, 9) if n == 10 else (10, 11))
                return quick5.plan_rows(self.rows, self._images.__getitem__)
            self._decode((0, 5, 6, 7, 8, 9) if n == 10 else (n-2, n-1))
            return quick8.plan(None, self.rows, reader=self._images.__getitem__,
                               map_fn=self._pool.map)
        except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
            return dict(hold=str(exc))
