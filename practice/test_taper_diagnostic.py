import hashlib
import io
import json
import unittest
import zipfile

from PIL import Image

if __package__:
    from .taper_diagnostic import diagnose, summarize
else:
    from taper_diagnostic import diagnose, summarize


def archive(corrupt=False):
    png = io.BytesIO()
    Image.new("L", (140, 140), 64).save(png, format="PNG")
    data = png.getvalue()
    digest = "bad" if corrupt else hashlib.sha256(data).hexdigest()
    frames = []
    for i, position in enumerate([1, 1, 2]):
        controls = dict(mag=125000, detector="inlens", tilt=0, stageX=position, stageY=0,
                        bsX=0, bsY=0)
        frames.append(dict(q=9, frame=i, file="sample.png", sha256=digest, pitch_m=1e-9,
                           role="target", practice_run=1, controls=controls))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        bundle.writestr("frames.json", json.dumps(frames))
        bundle.writestr("sample.png", data)
    return stream


class TestTaperDiagnostic(unittest.TestCase):
    def test_anonymous_repeats_and_abstention(self):
        report = diagnose(archive())
        self.assertNotIn("stageX", json.dumps(report, allow_nan=False))
        rows = report["runs"][0]["frames"]
        self.assertEqual([r["site"] for r in rows], [1, 1, 2])
        for name in ("ridges", "falloff", "two_slopes"):
            self.assertTrue(all(r[name] is None for r in rows))

    def test_equal_weight_per_site(self):
        rows = [dict(site=1, ridges=.1), dict(site=1, ridges=.2),
                dict(site=2, ridges=.3), dict(array=.4)]
        result = summarize(rows)
        self.assertEqual(result["ridges"]["n_sites"], 2)
        self.assertAlmostEqual(result["ridges"]["median_rad"], .225)
        self.assertIsNone(result["two_slopes"]["median_rad"])

    def test_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Image hash mismatch"):
            diagnose(archive(corrupt=True))
