"""Small, in-memory retrieval fixtures independent of practice archives."""
import io
import json
import unittest
import zipfile

import numpy as np

if __package__:
    from .visual_baseline import benchmark
else:
    from visual_baseline import benchmark


def frame(q, run=1, number=0, mag=1000, detector='bse', **extra):
    return dict(q=q, practice_run=run, frame=number, sha256=f'{q}-{run}-{number}',
                controls=dict(mag=mag, detector=detector), **extra)


def archive(rows, axes, attempts=None):
    out = io.BytesIO()
    values = np.zeros((len(axes), 576), np.float32)
    for i, axis in enumerate(axes):
        if axis is not None:
            values[i, axis] = 1
    buf = io.BytesIO()
    np.save(buf, values, allow_pickle=False)
    with zipfile.ZipFile(out, 'w') as z:
        z.writestr('frames.json', json.dumps(rows))
        z.writestr('structure_vectors.npy', buf.getvalue())
        if attempts is not None:
            z.writestr('submissions.json', json.dumps(attempts))
    return out


def query(q=2, axis=1, **extra):
    row = frame(q, 2, **extra)
    return archive([row], [axis], [dict(row, attempt=1)])


class VisualBaseline(unittest.TestCase):
    def test_first_submit_only_and_no_task_conditioning(self):
        ref = archive([frame(1, detector='etd'), frame(2)], [1, 2])
        rows = [frame(2, 2), frame(2, 2, 1)]
        subs = [dict(rows[1], attempt=2), dict(rows[0], attempt=1, feedback='PRIVATE')]
        out = benchmark([ref], archive(rows, [1, 2], subs))
        self.assertNotIn('PRIVATE', json.dumps(out))
        self.assertEqual(out['queries'], 1)
        self.assertEqual(out['methods']['cosine']['confusions'], {'2->1': 1})
        self.assertEqual(out['methods']['detector_scale']['correct'], 1)
        other = benchmark([ref], query(3))
        for name in ('cosine', 'detector_scale'):
            self.assertEqual(out['matches'][0][name], other['matches'][0][name])

    def test_scale_and_no_eligible_pool(self):
        ref = archive([frame(2, mag=1500)], [1])
        for mag in (1000, 2250):
            out = benchmark([ref], query(mag=mag))
            self.assertEqual(out['methods']['detector_scale']['correct'], 1)
        for mag in (999, 2251):
            out = benchmark([ref], query(mag=mag))
            self.assertIsNone(out['matches'][0]['detector_scale'])
            self.assertEqual(out['methods']['detector_scale']['returned'], 0)
        self.assertEqual(benchmark([ref], query(axis=None))['methods']['cosine']['returned'], 0)

    def test_calibration_exclusion(self):
        legacy = frame(2)
        legacy['controls'].update(stageX=.00059, stageY=-.00059)
        ref = archive([legacy, frame(3, role='calibration'), frame(5, role='target')], [1, 1, 3])
        out = benchmark([ref], query())
        self.assertEqual(out['inferred_calibrations'], 1)
        self.assertEqual(out['labeled_calibrations'], 1)
        self.assertEqual(out['retained_by_task'], {'5': 1})

    def test_disjoint_archives(self):
        ref = archive([frame(2)], [1])
        with self.assertRaises(ValueError):
            benchmark([ref], archive([frame(2)], [1], [dict(frame(2), attempt=1)]))
        duplicate = frame(2, 2)
        duplicate['sha256'] = frame(2)['sha256']
        with self.assertRaises(ValueError):
            benchmark([ref], archive([duplicate], [1], [dict(duplicate, attempt=1)]))

    def test_invalid_query_links(self):
        ref, row = archive([frame(2)], [2]), frame(3)
        for subs in ([], [dict(row, attempt=1)] * 2, [dict(row, frame=4, attempt=1)]):
            with self.assertRaises(ValueError):
                benchmark([ref], archive([row], [3], subs))


if __name__ == '__main__':
    unittest.main()
