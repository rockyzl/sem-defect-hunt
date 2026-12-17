"""In-memory historical examples for SEM tool selection. Read-only, no actions.

Reuse the index across queries. A known task and stage narrow the pool.
Detector and log magnification affect ranking, not eligibility, in soft mode.
Reference hashes and whole runs may be excluded. No historical values returned.
"""
from collections import defaultdict
import json
import math
import zipfile

import numpy as np
from PIL import Image

if __package__:
    from .visual_baseline import _read, _calibration, _key, _settings
    from .visual_index import encode
else:
    from visual_baseline import _read, _calibration, _key, _settings
    from visual_index import encode


def descriptor(image):
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16) or not a.size:
        raise ValueError("Expected an 8/16 bit grayscale frame")
    if a.dtype == np.uint16:
        a = (a >> 8).astype('uint8')
    return encode(Image.fromarray(a))


def phase(q, mag):
    """Default for native, unrotated views. Explicit calibration labels win."""
    if q == 9:
        return 'overview' if mag < 10000 else 'array' if mag < 100000 else 'pillar'
    if q == 3:
        return 'survey' if mag <= 100 else 'pads' if mag < 1000 else 'detail'
    if q in (4, 5, 8):
        return 'detail' if mag >= 1000 else 'overview' if mag == 100 else 'survey'
    return 'survey' if mag == 100 else 'detail'


def _feedback(archive):
    out = defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for sub in json.loads(z.read('submissions.json')):
            if sub['feedback'] in ('correct', 'value out of tolerance', 'not at the target',
                                   'target not sharp', 'target too small in the image'):
                out[_key(sub)].append((sub['attempt'], sub['feedback']))
    return {key: [v for _, v in sorted(values)] for key, values in out.items()}


class CaseIndex:
    def __init__(self, archives):
        seen, pool, vectors, labels = set(), [], [], {}
        for archive in archives:
            rows, matrix = _read(archive)
            runs = {_key(row)[:2] for row in rows}
            if runs & seen:
                raise ValueError('Ambiguous or repeated reference runs')
            seen.update(runs)
            labels.update(_feedback(archive))
            for row, vec in zip(rows, matrix):
                if not _calibration(row) and vec.any():
                    pool.append(row)
                    vectors.append(vec)
        if not pool:
            raise ValueError('No usable reference frames')
        detectors, mags = _settings(pool)
        self.buckets = {}
        self.digests = defaultdict(set)
        for row in pool:
            self.digests[row['sha256']].add(_key(row)[:2])
        indices = defaultdict(list)
        for i, row in enumerate(pool):
            indices[(row['q'], phase(row['q'], mags[i]))].append(i)
        for tag, ix in indices.items():
            keys = [_key(pool[i]) for i in ix]
            self.buckets[tag] = (np.stack([vectors[i] for i in ix]), detectors[ix], mags[ix],
                                 keys, [labels.get(k, []) for k in keys])

    def search(self, q, vector, detector, mag, *, exclude_run=None, digest=None, strict=False, k=3, verdict=None):
        if (type(q) is not int or not 1 <= q <= 9 or type(k) is not int or k < 1
                or not isinstance(detector, str) or detector.lower() not in ('bse','etd','inlens','lvd')
                or type(mag) not in (int, float) or not 0 < mag < math.inf):
            raise ValueError('Invalid task or scan settings')
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (576,) or not np.isfinite(query).all():
            raise ValueError('Invalid descriptor')
        bucket = self.buckets.get((q, phase(q, mag)))
        if bucket is None or not query.any():
            return []
        matrix, detectors, mags, keys, labels = bucket
        raw = matrix @ (query / np.linalg.norm(query))
        same = detectors == detector.lower()
        ratio = np.maximum(mags / mag, mag / mags)
        # Preserve less common acquisition modes. Weights are heuristics.
        scores = raw if strict else raw + .10 * same + .10 / ratio
        used = {exclude_run}
        if digest:
            used.update(r for task, r in self.digests.get(digest, ()) if task == q)
        hits = []
        for i in np.argsort(-scores, kind='stable'):
            _, run, frame = keys[i]
            if run in used or raw[i] <= 0 or (strict and (not same[i] or ratio[i] > 1.5)):
                continue
            if verdict == 'success' and labels[i] != ['correct']:
                continue
            if verdict == 'failure' and not any(v != 'correct' for v in labels[i]):
                continue
            used.add(run)
            hits.append(dict(q=q, practice_run=run, frame=frame, cosine=round(float(raw[i]), 4),
                             same_detector=bool(same[i]), scale_ratio=round(float(ratio[i]), 3),
                             feedback=list(labels[i])))
            if len(hits) == k:
                break
        return hits

    def related(self, q, image, detector, mag, **options):
        """Search by appearance. Only crack *descriptors* can rotate, never coordinates."""
        result = self.search(q,descriptor(image),detector,mag,**options)
        rotation = 0
        if q == 3 and phase(q,mag) == 'detail':
            extra = self.search(q,descriptor(np.rot90(image)),detector,mag,**options)
            if extra and (not result or extra[0]['cosine'] > result[0]['cosine']):
                result, rotation = extra, 90
        out = dict(descriptor_rotation_deg=rotation, matches=result)
        vec = descriptor(np.rot90(image) if rotation else image)
        for kind in ('success', 'failure'):
            links = self.search(q,vec,detector,mag,verdict=kind,**options)
            out[kind] = links[0] if links else None
        if out['success'] and out['failure'] and out['success']['practice_run'] == out['failure']['practice_run']:
            out['shared_run'] = True
        return out
