"""Offline first-submission retrieval from a fixed historical image index.

python practice/visual_baseline.py --reference ../SEM_Practice_Evidence.zip \
    ../SEM_First_Try_Evidence.zip --query ../SEM_Five_Task_Evidence.zip

Use the cached, normalized 576-component descriptors from visual_index.encode.
The image-only baseline picks maximum cosine over all usable references.
The comparison first restricts the pool by detector and magnification. Both
use the same reference split and calibration rules. Task labels are withheld
from the ranking function. A task match does not evaluate the submitted answer.
"""
import argparse
from collections import Counter
import io
import json
import math
import zipfile

import numpy as np


def _key(row):
    key = tuple(row[k] for k in ('q', 'practice_run', 'frame'))
    if (any(type(k) is not int for k in key) or not 1 <= key[0] <= 9
            or key[1] < 1 or key[2] < 0):
        raise ValueError('Invalid task, practice run or frame ID')
    return key


def _id(key):
    return dict(zip(('q', 'practice_run', 'frame'), key))


def _read(path, query=False):
    with zipfile.ZipFile(path) as archive:
        rows = json.loads(archive.read('frames.json'))
        vectors = np.load(io.BytesIO(archive.read('structure_vectors.npy')), allow_pickle=False)
        if query:
            # Only use the join key and attempt number. Never score or filter
            # on a submitted value, correctness, feedback or retrospective.
            first = [_key(s) for s in json.loads(archive.read('submissions.json'))
                     if s['attempt'] == 1]
    if (vectors.shape != (len(rows), 576) or vectors.dtype.kind != 'f'
            or not np.isfinite(vectors).all()):
        raise ValueError('Expected one finite 576-dimensional vector per frame')
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isclose(norms, 1) | (norms == 0)):
        raise ValueError('Expected normalized or blank vectors')
    keys = [_key(r) for r in rows]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Empty archive or duplicate frame IDs')
    if query:
        runs = {k[:2] for k in keys}
        if (len(first) != len(runs) or {k[:2] for k in first} != runs
                or not set(first).issubset(keys)):
            raise ValueError('Expected one first submission linked to a frame per run')
        selected = set(first)
        keep = [i for i, k in enumerate(keys) if k in selected]
        rows = [rows[i] for i in keep]
        vectors = vectors[keep]
        if any(r.get('role') == 'calibration' for r in rows):
            raise ValueError('First submission linked to a calibration frame')
    return rows, vectors


def _calibration(row):
    if row.get('role') is not None:
        return row['role'] == 'calibration'
    # Legacy frames have no role. Infer only high-magnification die corners.
    controls = row['controls']
    return (controls['mag'] >= 500
            and all(abs(controls.get(k, 0)) >= .00058 for k in ('stageX', 'stageY')))


def _settings(rows):
    detectors = np.array([r['controls']['detector'].lower() for r in rows])
    mags = np.array([r['controls']['mag'] for r in rows], dtype=float)
    if np.any(mags <= 0) or not np.isfinite(mags).all() or '' in detectors:
        raise ValueError('Invalid imaging settings')
    return detectors, mags


def nearest(vectors, query, eligible):
    """Return a row index without receiving task labels. Ties use archive order."""
    pool = np.flatnonzero(eligible & np.any(vectors, axis=1))
    if not len(pool) or not query.any():
        return None
    return int(pool[np.argmax(vectors[pool] @ query)])


def benchmark(references, query, max_scale_ratio=1.5):
    """Report task identification, eligible-label coverage and confusion counts."""
    if not 1 <= max_scale_ratio < math.inf:
        raise ValueError('Expected a finite scale ratio >= 1')
    rows, matrices, seen_runs = [], [], set()
    for path in references:
        ref, matrix = _read(path)
        runs = {_key(r)[:2] for r in ref}
        if runs & seen_runs:
            raise ValueError('Overlapping reference runs')
        seen_runs.update(runs)
        rows.extend(ref)
        matrices.append(matrix)
    queries, vectors = _read(query, query=True)
    if not rows or any(_key(r)[:2] in seen_runs for r in queries):
        raise ValueError('Missing references or overlapping query runs')
    digests = {r['sha256'] for r in rows}
    if any(r['sha256'] in digests for r in queries):
        raise ValueError('Identical image in reference and query archives')

    keep = [i for i, r in enumerate(rows) if not _calibration(r)]
    refs = [rows[i] for i in keep]
    if not refs:
        raise ValueError('No reference frames after calibration exclusion')
    matrix = np.vstack(matrices)[keep]
    detectors, mags = _settings(refs)
    query_detectors, query_mags = _settings(queries)
    missing = sum(r.get('role') is None for r in rows)
    labeled = sum(r.get('role') == 'calibration' for r in rows)
    reports = {name: dict(returned=0, true_task_eligible=0, correct=0,
                           correct_by_task=Counter(), confusions=Counter(),
                           single_task_pool=0)
               for name in ('cosine', 'detector_scale')}
    results = []
    for row, vector, det, mag in zip(queries, vectors, query_detectors, query_mags):
        key = _key(row)
        result = dict(query=_id(key))
        matched = (detectors == det) & (np.maximum(mag/mags, mags/mag) <= max_scale_ratio)
        for name, mask in [('cosine', np.ones(len(refs), dtype=bool)), ('detector_scale', matched)]:
            pick = nearest(matrix, vector, mask)
            result[name] = None if pick is None else _id(_key(refs[pick]))
            stats = reports[name]
            tasks = {refs[i]['q'] for i in np.flatnonzero(mask & np.any(matrix, axis=1))}
            stats['true_task_eligible'] += int(key[0] in tasks)
            stats['single_task_pool'] += int(len(tasks) == 1)
            if pick is None:
                continue
            pred = refs[pick]['q']
            stats['returned'] += 1
            if pred == key[0]:
                stats['correct'] += 1
                stats['correct_by_task'][str(key[0])] += 1
            else:
                stats['confusions'][f'{key[0]}->{pred}'] += 1
        results.append(result)
    return dict(reference_frames=len(rows), reference_runs=len(seen_runs),
                missing_reference_roles=missing, labeled_calibrations=labeled,
                inferred_calibrations=len(rows)-len(refs)-labeled,
                retained_frames=len(refs), retained_by_task=Counter(str(r['q']) for r in refs),
                queries=len(queries), queries_by_task=Counter(str(r['q']) for r in queries),
                query_roles=Counter(r.get('role', 'unknown') for r in queries),
                max_scale_ratio=max_scale_ratio, methods=reports, matches=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', nargs='+', required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--max-scale-ratio', type=float, default=1.5)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.reference, args.query, args.max_scale_ratio),
                     indent=2, allow_nan=False))
