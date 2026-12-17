"""Synthetic, offline checks for SEM dispatch and historical examples."""
import hashlib
import io
import json
import unittest
import zipfile

import numpy as np

if __package__:
    from .method_index import CaseIndex, descriptor, phase
    from .method_router import route
else:
    from method_index import CaseIndex, descriptor, phase
    from method_router import route


def scan(mag=1500, detector='bse'):
    return dict(
        controls=dict(mag=mag, detector=detector, res='1024x768', stageX=0, stageY=0,
                      rot=0, tilt=0, srot=0, bsX=0, bsY=0),
        readouts=dict(mag=mag, pixel=.127 / (mag * 1024), beam=True, touchAlarm=False,
                      charging=False, scan=dict(frozen=False), stage=dict(x=0, y=0, rot=0, tilt=0)))


def image():
    a = np.zeros((768, 1024), dtype='uint16')
    a[80:320, 80:240] = 53000
    return a


def reference():
    """Index rows include a repeated run, a calibration, and another phase."""
    rows, vectors = [], []
    a = image()

    def add(q, run, frame, pixels, mag=1500, det='bse', role='sample'):
        rows.append(dict(q=q, practice_run=run, frame=frame, role=role,
                         sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                         controls=dict(mag=mag, detector=det, stageX=.000123456)))
        vectors.append(descriptor(pixels))

    add(4, 1, 0, np.roll(a, 32, axis=0))
    add(4, 1, 1, a)
    add(4, 2, 0, np.roll(a, 8, axis=0), det='etd')
    add(4, 2, 1, np.roll(a, 48, axis=0), mag=600)
    add(4, 3, 0, np.roll(a, 16, axis=0), mag=3500)
    add(4, 4, 0, a, role='calibration')
    add(4, 5, 0, a, mag=600)
    add(3, 6, 0, np.rot90(a))
    add(3, 7, 0, np.rot90(a), mag=500)
    labels = [dict(q=4, practice_run=1, frame=frame, attempt=i, feedback=label,
                   answer_SI=dict(x=.000123456))
              for frame, i, label in [(0, 1, 'correct'), (1, 3, 'target not sharp'),
                                      (1, 2, 'not at the target'), (1, 4, 'untrusted')]]
    out, buf = io.BytesIO(), io.BytesIO()
    np.save(buf, np.stack(vectors), allow_pickle=False)
    with zipfile.ZipFile(out, 'w') as z:
        z.writestr('frames.json', json.dumps(rows))
        z.writestr('submissions.json', json.dumps(labels))
        z.writestr('structure_vectors.npy', buf.getvalue())
    return out


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = CaseIndex([reference()])
        cls.a = image()

    def test_run_dedup_and_feedback_isolation(self):
        hits = self.index.search(4, descriptor(self.a), 'bse', 1500, k=10)
        self.assertCountEqual([h['practice_run'] for h in hits], [1, 2, 3])
        self.assertEqual((hits[0]['practice_run'], hits[0]['frame']), (1, 1))
        self.assertEqual(hits[0]['feedback'], ['not at the target', 'target not sharp'])
        self.assertNotIn('123456', json.dumps(hits))
        hits[0]['feedback'].clear()
        strict = self.index.search(4, descriptor(self.a), 'bse', 1500, strict=True)
        self.assertEqual(len(strict), 1)
        self.assertEqual(len(strict[0]['feedback']), 2)
        with self.assertRaises(ValueError):
            CaseIndex([reference(), reference()])

    def test_hash_and_run_exclusion(self):
        digest = hashlib.sha256(self.a.tobytes()).hexdigest()
        hits = self.index.related(4, self.a, 'bse', 1500, digest=digest, exclude_run=2)
        self.assertEqual([m['practice_run'] for m in hits['matches']], [3])
        with self.assertRaises(ValueError):
            route(4, self.a, scan(), index=self.index)
        for invalid in (dict(digest=''), dict(digest='z'*64), dict(exclude_run=0),
                        dict(exclude_run=True), dict(exclude_run=-1)):
            with self.assertRaises(ValueError):
                route(4, self.a, scan(), index=self.index, **invalid)
        result = route(4, self.a, scan(), index=self.index, digest=digest, exclude_run=2)
        self.assertEqual(result['examples'], hits)
        self.assertFalse(result['submit'])

    def test_rotation_limited_to_pad_detail(self):
        before = self.a.copy()
        hit = self.index.related(3, self.a, 'bse', 1500)
        self.assertEqual(hit['descriptor_rotation_deg'], 90)
        self.assertEqual(hit['matches'][0]['cosine'], 1)
        self.assertEqual(self.index.related(3, self.a, 'bse', 500)['descriptor_rotation_deg'], 0)
        self.assertEqual(self.index.related(4, np.rot90(self.a), 'bse', 1500)['descriptor_rotation_deg'], 0)
        np.testing.assert_array_equal(self.a, before)

    def test_hash_excludes_the_whole_run_even_across_phases(self):
        survey = np.roll(self.a, 48, axis=0)
        digest = hashlib.sha256(survey.tobytes()).hexdigest()
        hits = self.index.related(4, survey, 'bse', 1500, digest=digest)
        self.assertCountEqual([m['practice_run'] for m in hits['matches']], [1, 3])

    def test_high_byte_and_invalid_descriptors(self):
        np.testing.assert_array_equal(descriptor(self.a), descriptor((self.a >> 8).astype('uint8')))
        self.assertEqual(self.index.search(4, np.zeros(576), 'bse', 1500), [])
        self.assertEqual(self.index.search(7, descriptor(self.a), 'bse', 1500), [])
        for vec in (np.zeros(575), np.full(576, np.nan)):
            with self.assertRaises(ValueError):
                self.index.search(4, vec, 'bse', 1500)


class RouterTests(unittest.TestCase):
    def test_question_guard_before_scan_or_lookup(self):
        for question in ('Q1 large particle diameter', 'Question 6 and Question 7', 'unknown',
                         'I am unsure whether there is a film. What is the side length of the square on the metalens?'):
            result = route(question, None, None, index=object())
            self.assertEqual(result['action'], 'clarify')
            self.assertIsNone(result['intent']['q'])
            self.assertFalse(result['submit'])
            self.assertNotIn('method', result)
        result = route('Q4 __import__("untrusted")', image(), scan())
        self.assertNotIn('untrusted', json.dumps(result))
        self.assertEqual(result['action'], 'annotate')

    def test_bad_scans_never_supply_measurements(self):
        a = image()
        for section, key, value in [('controls', 'rot', .1), ('controls', 'mag', 2000),
                                    ('readouts', 'beam', False), ('readouts', 'touchAlarm', True),
                                    ('readouts', 'pixel', float('nan')), ('readouts', 'charging', None)]:
            state = scan()
            state[section][key] = value
            self.assertEqual(route(4, a, state)['action'], 'check_scan')
        for bad in [a[1:], a.astype('uint8'), np.zeros_like(a)]:
            self.assertEqual(route(4, bad, scan())['action'], 'check_scan')
        state = scan()
        state['readouts']['charging'] = True
        self.assertEqual(route(4, a, state)['action'], 'rescan')
        self.assertEqual(route(4, a, scan(), calibration=True)['action'], 'calibrate')

    def test_unknown_detector_and_nonfinite_stage_block_lookup(self):
        for key, value in [('detector', 'fake'), ('stageX', float('inf')), ('stageY', float('nan'))]:
            state = scan()
            state['controls'][key] = value
            with self.subTest(key=key):
                result = route(4, image(), state)
                self.assertEqual(result['action'], 'check_scan')
                self.assertNotIn('method', result)

    def test_same_image_different_tasks_and_missing_context(self):
        a = image()
        for q, mag, det, action, output in [
            (1, 100, 'etd', 'rescan', 'stage_xy_m'),
            (2, 100, 'etd', 'rescan', 'diameter_m'),
            (3, 1500, 'bse', 'rescan', 'stage_xy_m'),
            (4, 650, 'bse', 'select_roi', 'stage_xy_m'),
            (5, 1500, 'bse', 'annotate', 'stage_xy_m'),
            (6, 1500, 'bse', 'need_overview', 'stage_xy_m'),
            (7, 1500, 'bse', 'need_overview', 'side_m'),
            (8, 650, 'bse', 'select_roi', 'stage_xy_m'),
            (9, 150000, 'etd', 'identify_site', 'angle_rad'),
        ]:
            with self.subTest(q=q):
                result = route(q, a, scan(mag, det))
                self.assertEqual((result['action'], result['output']), (action, output))
                self.assertEqual(result['phase'], phase(q, mag))
                self.assertFalse(result['submit'])
                json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
