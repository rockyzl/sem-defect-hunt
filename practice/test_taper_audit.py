import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

if __package__:
    from . import taper_audit as audit
else:
    import taper_audit as audit


def archive(corrupt=False):
    buffer = io.BytesIO()
    Image.new("L", (32, 32)).save(buffer, format="PNG")
    data = buffer.getvalue()
    frames = []
    for i, shift in enumerate((0, 0, 1, 2, 3)):
        controls = dict(mag=125000, tilt=0, detector="etd", stageX=1, stageY=0,
                        bsX=shift, bsY=0)
        frames.append(dict(q=9, practice_run=1, role="target", charging=False, frame=i,
                           elapsed_s=i, controls=controls, pitch_m=1e-9, file="image.png",
                           sha256="bad" if corrupt else hashlib.sha256(data).hexdigest()))
    frames[3]["elapsed_s"] = 20
    frames[4]["elapsed_s"] = 1
    # Neither the late timestamp nor the post-submission frame number is allowed.
    frames[3]["file"] = frames[4]["file"] = "must-not-read.png"
    submissions = [dict(q=9, practice_run=1, frame=3, attempt=1, accepted=True,
                        feedback="correct", answer_SI={"value": .125}, client_s=5)]
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as z:
        z.writestr("frames.json", json.dumps(frames))
        z.writestr("submissions.json", json.dumps(submissions))
        z.writestr("image.png", data)
    return result


class TestTaperAudit(unittest.TestCase):
    def test_same_submission_and_unknown(self):
        evidence = [(.08, audit.MISS), (.1, "correct")]
        for value, label in [(.0800003, "confirmed_miss"), (.1, "pass")]:
            score = audit.assess(dict(n_sites=3, median_rad=value), evidence)
            self.assertEqual((score["basis"], score["verdict"]), ("observed", label))
        score = audit.assess(dict(n_sites=2, median_rad=.100001), evidence)
        self.assertEqual(score["verdict"], "unknown")
        score = audit.assess(dict(n_sites=1, median_rad=.1), evidence)
        self.assertEqual(score["verdict"], "insufficient")

    def test_interval_is_unanimous(self):
        evidence = [(.09, audit.MISS), (.1, "correct")]
        for value, expected in [(.104, "pass"), (.14, "confirmed_miss"), (.119, "unknown")]:
            score = audit.assess(dict(n_sites=2, median_rad=value), evidence)
            self.assertEqual((score["basis"], score["verdict"]), ("interval", expected))

    def test_timing_grouping_and_redaction(self):
        measurements = [dict(ridges=x, falloff=None, two_slopes=None) for x in (.08, .12, .15)]
        with patch.object(audit.taper_diagnostic, "single", side_effect=measurements):
            report = audit.audit([archive()])
        run = report["runs"][0]
        self.assertEqual(run["frames"], [0, 1, 2])
        self.assertEqual(run["sites"], 2)
        self.assertEqual(run["methods"]["ridges"]["basis"], "observed")
        self.assertEqual(report["summary"]["ridges"]["pass"], 1)
        for key in ("stageX", "answer_SI", ".125"):
            self.assertNotIn(key, json.dumps(report, allow_nan=False))

    def test_filters_and_hash(self):
        first = dict(practice_run=1, frame=3, client_s=5)
        controls = dict(detector="inlens", tilt=0, mag=100000)
        frame = dict(q=9, practice_run=1, frame=3, elapsed_s=5, role="target",
                     charging=False, controls=controls)
        self.assertTrue(audit.eligible(frame, first))
        for bad in [dict(charging=True), dict(role="calibration"), dict(q=1),
                    dict(controls=dict(controls, detector="bse")),
                    dict(controls=dict(controls, tilt=10)), dict(controls=dict(controls, mag=60000))]:
            self.assertFalse(audit.eligible({**frame, **bad}, first))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.audit([archive(corrupt=True)])
