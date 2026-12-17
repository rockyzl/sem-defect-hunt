"""Case coverage, warm retrieval latency, and rule-based question diagnostics."""
import argparse
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

if __package__:
    from .method_index import CaseIndex, descriptor
    from .question_route import resolve
    from .visual_baseline import _read, _key
else:
    from method_index import CaseIndex, descriptor
    from question_route import resolve
    from visual_baseline import _read, _key


def _times(samples):
    return dict(median_ms=round(float(np.median(samples)), 4),
                p95_ms=round(float(np.percentile(samples, 95)), 4))


def evaluate_text(path):
    cases = json.loads(Path(path).read_text(encoding='utf-8'))
    stats = dict(clear=0, correct=0, wrong=0, abstained=0, unclear=0, safe_abstentions=0)
    for case in cases:
        q = resolve(case['text'])['q']
        expected = case['expected']
        if expected is None:
            stats['unclear'] += 1
            stats['safe_abstentions'] += int(q is None)
        else:
            stats['clear'] += 1
            stats['correct' if q == expected else 'abstained' if q is None else 'wrong'] += 1
    return stats


def benchmark(references, query):
    rows, cached = _read(query, query=True)
    with zipfile.ZipFile(query) as z:
        frames = [np.asarray(Image.open(io.BytesIO(z.read(r['file'])))) for r in rows]
    start = time.perf_counter()
    index = CaseIndex(references)
    cold_ms = (time.perf_counter()-start)*1000
    refkeys = {key[:2] for b in index.buckets.values() for key in b[3]}
    if any(_key(row)[:2] in refkeys for row in rows):
        raise ValueError('Whole runs must be held out')
    times, lookup_times, predictions = [], [], []
    for number, (row, frame) in enumerate(zip(rows, frames)):
        q, run, idx = _key(row)
        c = row['controls']
        v = descriptor(frame)
        if not np.allclose(v, cached[number], atol=1e-6):
            raise ValueError('Unexpected descriptor')
        def lookup(vec, strict):
            return index.search(q, vec, c['detector'], c['mag'], exclude_run=run,
                                digest=row['sha256'], strict=strict)
        item = dict(q=q, practice_run=run, frame=idx)
        for name, mode in [('hard', True), ('soft', False)]:
            h = lookup(v, mode)
            item[name] = dict(any_case=bool(h), top_has_verdict=bool(h and h[0]['feedback']),
                              any_verdict=any(t['feedback'] for t in h))
        linked = index.related(q,frame,c['detector'],c['mag'],exclude_run=run,digest=row['sha256'])
        hits = linked['matches']
        item['rotation_deg'] = linked['descriptor_rotation_deg']
        item['orientation_replay'] = dict(any_case=bool(hits),
                                          top_has_verdict=bool(hits and hits[0]['feedback']),
                                          any_verdict=any(t['feedback'] for t in hits))
        predictions.append(item)
        for _ in range(10):
            start = time.perf_counter()
            v = descriptor(frame)
            middle = time.perf_counter()
            lookup(v, False)
            end = time.perf_counter()
            times.append((middle-start)*1000)
            lookup_times.append((end-middle)*1000)
    summary = {mode: {metric:sum(i[mode][metric] for i in predictions)
                      for metric in ('any_case','top_has_verdict','any_verdict')}
               for mode in ('hard','soft','orientation_replay')}
    return dict(n_queries=len(rows), reference_count=sum(len(b[3]) for b in index.buckets.values()),
                timing_scope="In-memory native uint16, 10 warm repetitions per selected frame. Excludes I/O, measurement, model and network.",
                index_load_ms=round(cold_ms, 3), descriptor=_times(times), lookup=_times(lookup_times),
                known_task_stage_coverage=summary, results=predictions,
                text={name:evaluate_text(Path(__file__).with_name('question_'+name+'.json'))
                      for name in ('examples','holdout')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', nargs='+', required=True)
    parser.add_argument('--query', required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.reference,args.query), indent=2, allow_nan=False))
