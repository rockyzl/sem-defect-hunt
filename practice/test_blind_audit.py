import io
import json
import unittest
from zipfile import ZipFile

if __package__:
    from .validation.blind_audit import audit, classify, read_archive
else:
    from validation.blind_audit import audit, classify, read_archive


def obs(x, ok=False):
    return dict(answer_SI={"value": x}, accepted=ok,
                feedback="correct" if ok else "value out of tolerance")


def fixture():
    decisions, subs, runs = [], [], []
    for q, run, ok in [(8, 12, True), (8, 13, False), (9, 17, True)]:
        k = dict(q=q, practice_run=run)
        hold = run == 12
        helpers = ([dict(helper="locked9", out={"candidate": {"value": x}})
                    for x in (.163457, .235636)] if q == 9
                   else [dict(helper="locked8", out={"hold": "manual"} if hold else {"pixel": []})])
        decisions.append(dict(**k, helpers=helpers))
        subs.append(dict(**k, attempt=1, **obs(.235636, ok)))
        runs.append(dict(**k, submissions=1, first_accepted=ok, solved=ok,
                         panel_matches=2, panel_comparisons=3,
                         review="interactive recovery" if hold else "automatic",
                         program_before_review=dict(predicted=True, submitted_unchanged=False,
                                                    guard=None)))
    return decisions, subs, runs


class BlindAudit(unittest.TestCase):
    def test_exact_and_ambiguous(self):
        self.assertEqual(classify(.1, [obs(.1, True)]), ("pass", "exact"))
        self.assertEqual(classify(.1, [obs(.1)]), ("fail", "exact"))
        self.assertEqual(classify(.1, [obs(.105, True)])[0], "ambiguous")
        self.assertEqual(classify(.1, [obs(.1) | {"feedback": "timeout"}])[0], "ambiguous")

    def test_forced(self):
        self.assertEqual(classify(.108, [obs(.09), obs(.13), obs(.11, True)]),
                         ("pass", "forced"))
        self.assertEqual(classify(.06, [obs(.11, True)]), ("fail", "forced"))
        # Closed rejection intervals meet at exactly 0.1. No successful retry.
        self.assertEqual(classify(.10, [obs(.09), obs(.11), obs(.15)]), ("fail", "forced"))
        self.assertEqual(classify(.10, [obs(.0899), obs(.11)])[0], "ambiguous")
        self.assertEqual(classify(.09, [obs(.11, True)])[0], "ambiguous")

    def test_inconsistent_feedback(self):
        with self.assertRaises(ValueError):
            classify(.1, [obs(.1), obs(.1, True)])

    def test_first_candidate_and_sanitized_zip(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as z:
            for name, rows in zip(("decision_log", "submissions", "runs"), fixture()):
                z.writestr(name + ".json", json.dumps(rows))
            z.writestr("ignore.json", "malformed")
        out = read_archive(data)
        self.assertEqual(out["runs"][-1]["verdict"], "fail")
        self.assertEqual(out["q8"]["recovered"], 1)
        self.assertEqual(out["panels"], dict(matches=6, comparisons=9, mismatches=3))
        for text in ("163457", "235636", "answer_SI", "manual"):
            self.assertNotIn(text, json.dumps(out))

    def test_no_cherry_picking_after_abstention(self):
        d, s, r = fixture()
        d[-1]["helpers"][0]["out"]["candidate"]["value"] = None
        r[-1]["program_before_review"].update(predicted=False, submitted_unchanged=None)
        self.assertEqual(audit(d, s, r)["q9"]["before_review"]["abstained"], 1)

    def test_mismatch_rejected(self):
        d, s, r = fixture()
        r[-1]["program_before_review"]["submitted_unchanged"] = True
        with self.assertRaises(ValueError):
            audit(d, s, r)
