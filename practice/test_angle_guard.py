import json
import unittest

if __package__:
    from .validation.angle_guard import advise, replay
else:
    from validation.angle_guard import advise, replay


def report(*pairs):
    sites = list(range(len(pairs)))
    frames = [
        dict(site=s, detector=d, marks={"ridges": {"width_nm": 100},
                                        "contact": {"width_nm": width}})
        for s, pair in enumerate(pairs)
        for d, width in zip(("inlens", "etd"), pair)
    ]
    return dict(frames=frames, paired_sites=sites, sensitivity={"worst": .05},
                reasons=[], summary={m: dict(paired_sites=sites)
                                     for m in ("ridges", "contact")})


class AngleGuard(unittest.TestCase):
    def test_same_sign_at_multiple_sites_with_close_detectors(self):
        for widths in [((110, 111), (112, 110)), ((90, 89), (86, 88))]:
            result = advise(report(*widths))
            self.assertTrue(result["shared_bias_risk"])
            self.assertTrue(result["advisory"])
            self.assertFalse(result["read9_hold"])

    def test_no_shared_signal_for_mixed_or_weak_evidence(self):
        for pair in [(89, 88), (109, 111), (111, 89), (None, 111), (float("nan"), 111)]:
            self.assertFalse(advise(report((111, 112), pair))["shared_bias_risk"])

    def test_latest_frame_and_matched_optics_only(self):
        r = report((111, 112), (113, 114), (112, 116))
        r["paired_sites"] = [0, 1]
        r["frames"].extend([r["frames"][0]] * 5)
        r["frames"].append(dict(site=1, detector="etd", marks={}))
        self.assertEqual(advise(r)["compared_sites"], 1)
        self.assertFalse(advise(r)["comparison_available"])
        self.assertFalse(advise(r)["shared_bias_risk"])

    def test_existing_hold_survives_missing_ridges(self):
        r = report()
        r["reasons"] = ["refocus"]
        self.assertEqual(advise(r)["reasons"], ["refocus"])
        self.assertTrue(advise(r)["advisory"])
        self.assertFalse(advise(r)["shared_bias_risk"])

    def test_replay_does_not_use_or_export_answers(self):
        r = report((110, 112), (111, 112))
        before = advise(r)
        r.update(review_rad="private", SI={"value": "private"}, correct=True)
        self.assertEqual(before, advise(r))
        result = replay(lambda _: r, [20])
        self.assertNotIn("private", json.dumps(result))
        self.assertGreaterEqual(result["runs"][0]["elapsed_s"], 0)
