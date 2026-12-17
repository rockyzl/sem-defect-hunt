"""Synthetic observations only. No stored answers, frames, or network."""
import contextlib
import io
import json
import math
import unittest
from unittest.mock import patch

from submit_guard import assess, main, template


def sample(q):
    mag = 50000 if q == 9 else 5000
    c = dict(res='1024x768', tilt=0, rot=0, srot=0, bsX=0, bsY=0, mag=mag,
             stageX=10e-6, stageY=-2e-6)
    r = dict(stage=dict(tilt=0, rot=0, x=c['stageX'], y=c['stageY']),
             mag=mag, pixel=.127 / (1024 * mag), beam=True, touchAlarm=False,
             charging=False, scan=dict(frozen=False))
    record = dict(q=q, state=dict(controls=c, readouts=r), fresh=True, visible=True,
                  sharp=True)
    if q == 9:
        return dict(record, test_array=True, outer_edge_resolved=True,
                    radii_px=[[40, 80], [42, 82]], edge_error_px=1)
    evidence = {4: dict(m4=True, full_width_break=True),
                5: dict(m3=True, metal_particle=True, adjacent_tracks=True,
                        contact_a=True, contact_b=True),
                8: dict(in_comb_gap=True, isolated=True)}
    return dict(record, span_px=24, center_px=[512, 384], repeat_um=[10, -2],
                uncertainty_um=.08, **evidence[q])


class SubmitGuard(unittest.TestCase):
    def blocked(self, record, reason=None):
        result = assess(record)
        self.assertEqual(result['recommendation'], 'inspect_again')
        self.assertNotIn('proposal', result)
        self.assertTrue(result['blocked_by'])
        if reason:
            self.assertIn(reason, result['blocked_by'])
        json.dumps(result, allow_nan=False)
        return result

    def test_ready_is_only_a_review(self):
        for q in (4, 5, 8, 9):
            result = assess(sample(q))
            self.assertEqual(result['recommendation'], 'ready_for_review')
            self.assertEqual(result['blocked_by'], [])
            self.assertEqual(set(result), {'recommendation', 'checks', 'blocked_by',
                                           'metrics', 'proposal'})
            json.dumps(result, allow_nan=False)

    def test_missing_observations_and_wrong_types(self):
        for q in (4, 5, 8, 9):
            self.blocked(template(q, sample(q)['state']))
            for key in sample(q):
                with self.subTest(q=q, key=key):
                    record = sample(q)
                    del record[key]
                    self.blocked(record)
                    for value in (1, 'true', None, float('nan'), float('inf')):
                        if sample(q)[key] is True:
                            self.blocked(dict(record, **{key: value}), key)
        for obj in (None, [], {}, {'q': True}, {'q': 4.0}, {'q': []}, {'q': 1}):
            self.blocked(obj, 'supported_task')

    def test_numeric_values_must_be_real_and_finite(self):
        for v in (float('nan'), float('inf'), -math.inf, True, '1', None, 10**400):
            for key, value in (('center_px', [512, v]), ('span_px', v),
                               ('repeat_um', [v, -2]), ('uncertainty_um', v)):
                self.blocked(dict(sample(4), **{key: value}))
            self.blocked(dict(sample(9), radii_px=[[34, 70], [v, 70]]), 'pillar_radii')
            self.blocked(dict(sample(9), edge_error_px=v), 'edge_error')
            record = sample(4)
            record['state']['readouts']['pixel'] = v
            self.blocked(record, 'scale')

    def test_active_scan_and_charging_are_independent_of_manual_sharpness(self):
        for q in (4, 5, 8, 9):
            for update, reason in ((dict(beam=False), 'scan'), (dict(touchAlarm=True), 'scan'),
                                   (dict(scan={'frozen': True}), 'scan'),
                                   (dict(charging=True), 'no_charging'),
                                   (dict(charging=0), 'no_charging')):
                record = sample(q)
                record['state']['readouts'].update(update)
                self.blocked(record, reason)
            record = sample(q)
            record['state']['readouts'].update(focus=.03, wd=.03)
            self.blocked(dict(record, sharp=False), 'sharp')
            self.blocked(dict(record, fresh=False), 'fresh')
            self.blocked(dict(record, visible=False), 'visible')

    def test_geometry_and_state_must_match(self):
        for change, reason in ((dict(res='512x384'), 'geometry'), (dict(mag=4000), 'scale'),
                               (dict(bsX=1e-6), 'geometry'), (dict(stageX=0), 'stage')):
            record = sample(5)
            record['state']['controls'].update(change)
            self.blocked(record, reason)
        for q in (4, 9):
            record = sample(q)
            record['state']['readouts']['stage']['tilt'] = .1
            self.blocked(record, 'geometry')
            self.blocked(dict(record, state={'readouts': []}))
        record = sample(4)
        record['state']['controls']['stageX'] = .0006
        record['state']['readouts']['stage']['x'] = .0006
        self.blocked(dict(record, center_px=[510, 384], repeat_um=[600, -2]), 'stage_range')

    def test_minimum_and_empirical_margin_are_distinct(self):
        record = sample(4)
        self.blocked(dict(record, span_px=14.9), 'minimum_span')
        result = self.blocked(dict(record, span_px=15), 'size_margin')
        self.assertTrue(result['checks']['minimum_span'])
        self.assertEqual(assess(dict(record, span_px=20))['blocked_by'], [])
        self.blocked(dict(record, center_px=[11, 384]), 'inside_frame')

    def test_stage_signs_and_units(self):
        record = sample(4)
        record['center_px'] = [509, 388]
        pitch = record['state']['readouts']['pixel']
        x, y = assess(record)['proposal']['stage_m']
        self.assertAlmostEqual(x, 10e-6 + 3 * pitch, places=14)
        self.assertAlmostEqual(y, -2e-6 - 4 * pitch, places=14)

    def test_registration_disagreement_and_residual_errors_add(self):
        fields = dict(repeat_um=[10.3, -1.6], uncertainty_um=.08)
        self.assertFalse(assess(dict(sample(5), **fields))['blocked_by'])
        result = self.blocked(dict(sample(8), **fields), 'location_budget')
        self.assertAlmostEqual(result['metrics']['repeat_delta_um'], .5)
        fields['uncertainty_um'] = .09  # pixel rounding also consumes budget
        self.blocked(dict(sample(4), **fields), 'location_budget')
        self.blocked(dict(sample(8), uncertainty_um=0), 'uncertainty')

    def test_lookalikes_are_blocked(self):
        self.blocked(dict(sample(4), full_width_break=False), 'full_width_break')
        for flag in ('m3', 'metal_particle', 'adjacent_tracks', 'contact_a', 'contact_b'):
            self.blocked(dict(sample(5), **{flag: False}), flag)
        self.blocked(dict(sample(8), in_comb_gap=False), 'in_comb_gap')
        self.blocked(dict(sample(8), isolated=False), 'isolated')
        self.blocked(dict(sample(8), span_px=42), 'submicron')

    def test_angle_uses_radius_difference_and_radians(self):
        record = sample(9)
        result = assess(record)
        pitch = record['state']['readouts']['pixel'] * 1e6
        self.assertAlmostEqual(result['proposal']['angle_rad'], math.atan(40 * pitch / .6))
        lo, hi = result['metrics']['angle_range_rad']
        self.assertAlmostEqual(lo, math.atan(38 * pitch / .6))
        self.assertAlmostEqual(hi, math.atan(42 * pitch / .6))
        self.assertNotIn('minimum_span', result['checks'])

    def test_ambiguous_or_disagreeing_edges(self):
        record = sample(9)
        self.blocked(dict(record, outer_edge_resolved=False), 'outer_edge_resolved')
        self.blocked(dict(record, radii_px=[[40, 80]]), 'pillar_radii')
        self.blocked(dict(record, radii_px=[[40, 80], [82, 42]]), 'consistent_taper')
        self.blocked(dict(record, radii_px=[[40, 40], [40, 41]]), 'edges_separated')
        self.blocked(dict(record, radii_px=[[40, 80], [40, 96]]), 'angle_budget')
        self.blocked(dict(record, edge_error_px=2), 'angle_budget')
        self.blocked(dict(record, edge_error_px=0), 'edge_error')

    def test_cli(self):
        for obj, status in ((sample(4), 0), (template(9), 1)):
            with patch('sys.stdin', io.StringIO(json.dumps(obj))), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([]), status)
                self.assertEqual(json.loads(out.getvalue()), assess(obj))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(['--template', '4']), 0)
            self.assertEqual(json.loads(out.getvalue()), template(4))
        summary = dict(sample(5)['state'], run={'actions_used': 9})
        with patch('builtins.open', return_value=io.StringIO(json.dumps(summary))), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(['--template', '5', 'scan.json']), 0)
            blank = json.loads(out.getvalue())
            self.assertEqual(blank['state'], sample(5)['state'])
            self.blocked(blank, 'sharp')
        with patch('sys.stdin', io.StringIO('{')), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as error:
            main([])
        self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
