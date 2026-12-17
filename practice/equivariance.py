"""Test geometric self-consistency of offline estimates on native practice PNGs.

Each sample contributes one baseline plus deterministic edits of the same
pixels. Matching the baseline cannot rule out a common error in target choice,
physical scale or boundary selection. No submitted answer is used as a label.
"""
import argparse
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image

if __package__:
    from . import lens_square, pad_crack, particle_size
else:
    import lens_square, pad_crack, particle_size


# Each translation exceeds the location tolerance at both archive detail scales.
# Values are x/y signs and integer shifts of the image, in native pixels.
TRANSFORMS = {
    'right_up': (1, 1, 37, -23),
    'left_down': (1, 1, -41, 29),
    'flip_x': (-1, 1, 0, 0),
    'flip_y': (1, -1, 0, 0),
    'half_turn': (-1, -1, 0, 0),
}
IDENTITY = (1, 1, 0, 0)
TOLERANCE = {2: .04, 3: 1.5, 6: 3., 7: .03}


def transform(image, edit):
    """Direct reflection and integer translation. Extend edges without wrapping."""
    sx, sy, dx, dy = edit
    h, w = image.shape
    x = np.clip(np.arange(w) - dx, 0, w-1)
    y = np.clip(np.arange(h) - dy, 0, h-1)
    return image[::sy, ::sx][np.ix_(y, x)]


def residual(q, baseline, changed, shape, pitch_um, edit):
    """Return µm of location mismatch or fractional change in measured size.

    Positions are [column, row] in pixels with the first pixel at (0.5, 0.5).
    Size estimates must be positive scalars in matching units.
    """
    if q not in TOLERANCE or not 0 < pitch_um < math.inf:
        raise ValueError('Unsupported task or scale')
    if q in (2, 7):
        if not (0 < baseline < math.inf and 0 < changed < math.inf):
            raise ValueError('Expected positive finite sizes')
        return abs(changed / baseline - 1)
    h, w = shape
    sx, sy, dx, dy = edit
    x, y = baseline
    expected = (x if sx == 1 else w-x, y if sy == 1 else h-y)
    error = pitch_um * math.dist(changed, [expected[0]+dx, expected[1]+dy])
    if not math.isfinite(error):
        raise ValueError('Invalid point')
    return error


def _state(frame, edit, detail_pitch_m):
    """Reconstruct geometry for the offline lens functions, not live scan QA.

    The two frames get the same pixel edit at different pitches. Adjust the
    survey origin to keep one physical mapping. The detail origin is only
    reflected; its expected shift remains fully observable in the output.
    """
    c, stage = dict(frame['controls'], res='1024x768'), dict(frame['stage_m'])
    pitch = frame['pitch_m']
    for axis, sign, shift in zip('xy', edit[:2], edit[2:]):
        stage[axis] = sign*stage[axis] + shift*(pitch - detail_pitch_m)
        c['stage'+axis.upper()] = stage[axis]
    # These scan switches are placeholders for the saved-frame adapter.
    r = dict(stage=stage, mag=c['mag'], pixel=pitch, charging=frame['charging'],
             beam=True, touchAlarm=False, scan=dict(frozen=False))
    return dict(controls=c, readouts=r)


def _estimate(q, frames, edit):
    raw, meta = frames[-1]
    pitch = meta['pitch_m']
    image = transform(raw, edit)
    if q == 2:
        try:
            return particle_size.measure(image, pitch*1e6)['diameter_um']
        except ValueError:
            return None
    if q == 3:
        hits = pad_crack.candidates(image, pitch*1e6, n=1)
        return hits[0]['image_xy'] if hits else None
    wide, wide_meta = frames[0]
    s = lens_square.survey(transform(wide, edit), _state(wide_meta, edit, pitch), q)
    if s['status'] != 'zoom':
        return None
    detail = lens_square.measure(image, _state(meta, edit, pitch), s)
    if detail['status'] != 'review':
        return None
    return detail['image_xy'] if q == 6 else detail['side_um']


def check(q, frames):
    """Stateless check on [(uint16 image, frames.json row), ...] from one run.

    Use one clean BSE detail for Q2 or Q3, and the survey then detail for
    Q6/7. No positions, answer values or original pixels enter the report.
    """
    if q not in TOLERANCE or len(frames) != (2 if q in (6, 7) else 1):
        raise ValueError('Unexpected question or frame count')
    raw, meta = frames[-1]
    for image, row in frames:
        c = row['controls']
        if (image.dtype != np.uint16 or image.shape != (768, 1024)
                or row['q'] != q or row['practice_run'] != meta['practice_run']
                or c['detector'] != 'bse' or row['charging'] is not False
                or not 0 < row['pitch_m'] < 1e-5
                or not math.isclose(row['pitch_m'] * 1024 * c['mag'], .127, rel_tol=.002)):
            raise ValueError('Expected compatible calibrated native BSE frames')
    native = _estimate(q, frames, IDENTITY)
    deltas = {}
    flags = []
    if native is not None:
        for name, edit in TRANSFORMS.items():
            changed = _estimate(q, frames, edit)
            if changed is None:
                deltas[name] = None
                continue
            error = residual(q, native, changed, raw.shape, meta['pitch_m']*1e6, edit)
            deltas[name] = round(error, 9)
            if error > TOLERANCE[q]:
                flags.append(name)
    measured = sum(x is not None for x in deltas.values())
    status = ('native_missing' if native is None else 'disagreement' if flags
              else 'incomplete' if measured < len(TRANSFORMS) else 'stable')
    return dict(q=q, practice_run=meta['practice_run'], frames=[r['frame'] for _,r in frames],
                status=status, within=measured-len(flags), exceeded=flags,
                unavailable=len(TRANSFORMS)-measured, deltas=deltas)


def _read(archive, row):
    blob = archive.read(row['file'])
    if hashlib.sha256(blob).hexdigest() != row['sha256']:
        raise ValueError('Frame digest mismatch')
    with Image.open(io.BytesIO(blob)) as image:
        return np.array(image), row


def _summary(rows):
    return dict(samples=len(rows), stable=sum(r['status']=='stable' for r in rows),
                disagreement=sum(bool(r['exceeded']) for r in rows),
                with_missing=sum(bool(r['unavailable']) for r in rows),
                planned=len(rows)*len(TRANSFORMS), within=sum(r['within'] for r in rows),
                exceeded=sum(len(r['exceeded']) for r in rows),
                unavailable=sum(r['unavailable'] for r in rows))


def replay(path):
    groups = defaultdict(list)
    rows, surveys = [], []
    with zipfile.ZipFile(path) as z:
        for row in json.loads(z.read('frames.json')):
            if row['q'] in TOLERANCE:
                groups[row['q'], row['practice_run']].append(row)
        # Only the frame identifier of each first submission is needed for Q3.
        first = {r['practice_run']: r['frame'] for r in json.loads(z.read('submissions.json'))
                 if r['q'] == 3 and r['attempt'] == 1}
        for (q, run), frames in sorted(groups.items()):
            frames.sort(key=lambda r: r['frame'])
            if q == 2:
                chosen = [r for r in frames if r['role']=='target'
                          and r['controls']['detector']=='bse' and r['charging'] is False]
            elif q == 3:
                chosen = [r for r in frames if r['frame']==first[run]]
                surveys.append(check(q, [_read(z, frames[0])]))
            else:
                chosen = [frames[0], frames[-1]]
            rows.append(check(q, [_read(z, r) for r in chosen]))
    return dict(
        source='SEM_Five_Task_Evidence.zip / native uint16 PNGs checked against frames.json SHA-256',
        scope='Q2 clean BSE detail, Q3 first submission, Q6/7 overview plus last frame. Q3 opening views are separate diagnostics on the same runs.',
        limits='Same pixels, same method, dependent edits. Stability permits shared bias. No hidden truth or acceptance prediction. Missing estimates count as unavailable.',
        units='Q2/7 absolute fractional change relative to native size. Q3/6 Euclidean residual from expected transformed target center in micrometres.',
        geometry='[x sign, y sign, dx px, dy px]. Edge replication, no interpolation. Lens survey origins adjusted for pitch. Offline scan switches assumed usable.',
        transforms=TRANSFORMS, tolerance=TOLERANCE, summary=_summary(rows),
        by_task={q:_summary([r for r in rows if r['q']==q]) for q in TOLERANCE},
        samples=rows, q3_opening=dict(summary=_summary(surveys), samples=surveys))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(replay(parser.parse_args().archive), indent=2, allow_nan=False))
