import io
import importlib.util
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

if __package__:
    from . import registry
else:
    import registry


class RegistryTests(unittest.TestCase):
    def test_baseline(self):
        data = json.loads((registry.RESULTS / "practice-registry.json").read_text(encoding="utf-8"))
        baseline = [r for r in data if r["source"] not in (
            registry.VALIDATION, registry.FOLLOWUP, registry.STABILITY, registry.ACCURACY, registry.ANGLE)]
        self.assertEqual(len(baseline), 98)
        self.assertEqual(registry._ordered(baseline), baseline)
        self.assertEqual(sum(r["frames"] for r in baseline), 643)
        self.assertEqual(sum(len(r["attempts"]) for r in baseline), 118)
        self.assertEqual(sum(r["first"] for r in baseline), 73)
        self.assertEqual(sum(r["solved"] for r in baseline), 85)
        self.assertEqual([(r["q"], r["run"]) for r in baseline if not r["attempts"]],
                         [(1, n) for n in (8, 9, 12, 14, 15, 17, 18)])

    def test_validation_projection(self):
        archive = io.BytesIO()
        run = dict(q=3, practice_run=2, frame_count=2, submissions=2,
                   first_accepted=False, solved=True)
        submissions = [
            dict(q=3, practice_run=2, attempt=n, accepted=n == 2, frame=n-1, client_s=n*10,
                 feedback=feedback, answer_SI="omit this field")
            for n, feedback in enumerate(["target not sharp", "correct"], 1)
        ]
        with ZipFile(archive, "w") as z:
            z.writestr("runs.json", json.dumps([run]))
            z.writestr("submissions.json", json.dumps(submissions[::-1]))
        old = [registry._row(3, 1, "Pilot", 1, [], "local")]
        with patch.object(registry, "ZipFile", lambda _: ZipFile(archive)):
            rows = registry.append_validation(old, "batch.zip")
            self.assertEqual(len(old), 1)
            self.assertFalse(rows[-1]["first"])
            self.assertTrue(rows[-1]["solved"])
            self.assertEqual([a["s"] for a in rows[-1]["attempts"]], [10, 20])
            self.assertNotIn("omit this field", json.dumps(rows))
            with self.assertRaises(ValueError):
                registry.append_validation(rows, "batch.zip")
            with self.assertRaises(ValueError):
                registry.append_validation([], "batch.zip")

    def test_reject_unknown_feedback(self):
        with self.assertRaises(ValueError):
            registry._attempt(False, "unexpected raw response", 0, 0)

    def followup_fixture(self, *, drop_last=False):
        old = json.loads((registry.RESULTS / "practice-registry.json").read_text(encoding="utf-8"))
        old = [r for r in old if r["source"] not in (
            registry.FOLLOWUP, registry.STABILITY, registry.ACCURACY, registry.ANGLE)]
        runs, submissions = [], []
        for q, start in ((4, 12), (5, 9), (8, 9), (9, 14)):
            for n in range(start, start + 3):
                if drop_last and q == 9 and n == 16:
                    continue
                retry = q == 9 and n == 14
                runs.append(dict(q=q, practice_run=n, frame_count=2, submissions=2 if retry else 1,
                                 first_accepted=not retry, solved=True))
                if retry:
                    submissions.append(dict(q=q, practice_run=n, attempt=1, accepted=False,
                                            feedback="value out of tolerance", frame=0, client_s=2))
                submissions.append(dict(q=q, practice_run=n, attempt=2 if retry else 1,
                                        accepted=True, feedback="correct", frame=1,
                                        client_s=4 if retry else 3, answer_SI="omit this field"))
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr("runs.json", json.dumps(runs[::-1]))
            z.writestr("submissions.json", json.dumps(submissions[::-1]))
        with patch.object(registry, "ZipFile", lambda _: ZipFile(archive)):
            return old, registry.append_followup(old, "batch.zip")

    def test_followup_separation(self):
        old, rows = self.followup_fixture()
        self.assertEqual(len(old), 122)
        self.assertEqual([r for r in rows if r["source"] != registry.FOLLOWUP], old)
        fresh = [r for r in rows if r["source"] == registry.FOLLOWUP]
        self.assertEqual(len(fresh), 12)
        self.assertEqual(sum(r["first"] for r in fresh), 11)
        self.assertEqual(sum(r["solved"] for r in fresh), 12)
        self.assertNotIn("omit this field", json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "Expected three new"):
            self.followup_fixture(drop_last=True)

    def stability_fixture(self, *, drop_last=False, original_review="automatic"):
        _, old = self.followup_fixture()
        runs, submissions = [], []
        for q, start in ((8, 12), (9, 17)):
            for n in range(start, start+5):
                if drop_last and (q, n) == (9, 21):
                    continue
                retry = (q, n) == (8, 13)
                review = ("interactive angle selection" if q == 9 else
                          ("interactive recovery" if retry else original_review))
                runs.append(dict(q=q, practice_run=n, review=review,
                                 stability_note="recovered" if retry else "omit this note",
                                 frame_count=3, submissions=1+int(retry), first_accepted=not retry,
                                 solved=True))
                for i in range(1, 2+int(retry)):
                    ok = i == 1+int(retry)
                    submissions.append(dict(q=q, practice_run=n, attempt=i, accepted=ok,
                                            feedback="correct" if ok else "not at the target",
                                            frame=i, client_s=5*i, answer_SI="omit this answer"))
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr("runs.json", json.dumps(runs[::-1]))
            z.writestr("submissions.json", json.dumps(submissions[::-1]))
        with patch.object(registry, "ZipFile", lambda _: ZipFile(archive)):
            return old, registry.append_stability(old, "batch.zip")

    def test_stability_projection(self):
        old, rows = self.stability_fixture()
        self.assertEqual(len(old), 134)
        self.assertEqual(len(rows), 144)
        self.assertEqual([r for r in rows if r["source"] != registry.STABILITY], old)
        self.assertNotIn("omit this", json.dumps(rows))
        batch = [r for r in rows if r["source"] == registry.STABILITY]
        self.assertEqual(sum(r["first"] for r in batch), 9)
        self.assertEqual(sum(r["solved"] for r in batch), 10)
        self.assertEqual(batch[1]["note"], registry.STABILITY_NOTES["recovered"])
        self.assertEqual(batch[1]["review"], "interactive recovery")
        with self.assertRaisesRegex(ValueError, "Expected five stability"):
            self.stability_fixture(drop_last=True)
        with self.assertRaisesRegex(ValueError, "Unknown stability"):
            self.stability_fixture(original_review="untrusted")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.stability_fixture(original_review="interactive angle selection")

    def accuracy_fixture(self, *, last=29, first_review="automatic", truncate_history=False):
        _, old = self.stability_fixture()
        if truncate_history:
            old = old[:-1]
        runs, submissions = [], []
        for q, specimens in ((8, range(17, 21)), (9, range(22, last+1))):
            for n in specimens:
                review = ("interactive angle selection" if q == 9 else
                          ("interactive recovery" if n == 18 else first_review))
                count = {22: 2, 23: 3, 24: 0}.get(n, 1)
                solved = n not in (23, 24)
                runs.append(dict(q=q, practice_run=n, frame_count=5, submissions=count,
                                 solved=solved, first_accepted=(count == 1 if count else None),
                                 review=review, stability_note="reacquired" if n == 18 else "omit this"))
                for i in range(1, count+1):
                    ok = i == count and solved
                    submissions.append(dict(q=q, practice_run=n, attempt=i, accepted=ok,
                                            feedback="correct" if ok else "value out of tolerance",
                                            frame=i, client_s=3*i, answer_SI="omit this"))
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr("runs.json", json.dumps(runs[::-1]))
            z.writestr("submissions.json", json.dumps(submissions[::-1]))
        with patch.object(registry, "ZipFile", lambda _: ZipFile(archive)):
            return old, registry.append_accuracy(old, "batch.zip")

    def test_accuracy_projection(self):
        old, rows = self.accuracy_fixture()
        self.assertEqual(len(old), 144)
        self.assertEqual(len(rows), 156)
        self.assertEqual([r for r in rows if r["source"] != registry.ACCURACY], old)
        fresh = [r for r in rows if r["source"] == registry.ACCURACY]
        self.assertEqual([r["run"] for r in fresh if r["q"] == 8], [17,18,19,20])
        self.assertEqual([r["run"] for r in fresh if r["q"] == 9], list(range(22,30)))
        self.assertEqual(sum(r["first"] for r in fresh), 9)
        self.assertEqual(sum(r["solved"] for r in fresh), 10)
        self.assertEqual(fresh[1]["note"], registry.STABILITY_NOTES["reacquired"])
        self.assertEqual(fresh[1]["review"], "interactive recovery")
        self.assertEqual(fresh[6]["attempts"], [])
        self.assertNotIn("omit this", json.dumps(rows))

    def test_accuracy_rejects_bad_batches(self):
        for last in (28, 30):
            with self.assertRaisesRegex(ValueError, "Expected accuracy"):
                self.accuracy_fixture(last=last)
        with self.assertRaisesRegex(ValueError, "144-run"):
            self.accuracy_fixture(truncate_history=True)
        with self.assertRaisesRegex(ValueError, "Unknown stability"):
            self.accuracy_fixture(first_review="omit this")

    def angle_fixture(self, numbers=range(30, 38), review="interactive angle selection"):
        _, old = self.accuracy_fixture()
        runs, submissions = [], []
        for n in numbers:
            retry = n == 33
            runs.append(dict(q=9, practice_run=n, frame_count=12, submissions=1+int(retry),
                             solved=True, first_accepted=not retry, review=review,
                             stability_note="edge_disagreement" if retry else "omit this"))
            for i in range(1, 2+int(retry)):
                ok = i == 1+int(retry)
                submissions.append(dict(q=9, practice_run=n, attempt=i, accepted=ok,
                                        feedback="correct" if ok else "value out of tolerance",
                                        frame=10, client_s=12*i, answer_SI="omit this"))
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr("runs.json", json.dumps(runs[::-1]))
            z.writestr("submissions.json", json.dumps(submissions[::-1]))
        with patch.object(registry, "ZipFile", lambda _: ZipFile(archive)):
            return old, registry.append_angle(old, "batch.zip")

    def test_angle_projection(self):
        old, rows = self.angle_fixture()
        self.assertEqual(len(rows), 164)
        self.assertEqual(rows[:156], old)
        fresh = [r for r in rows if r["source"] == registry.ANGLE]
        self.assertEqual([(r["q"], r["run"]) for r in fresh], [(9,n) for n in range(30,38)])
        self.assertEqual(sum(r["first"] for r in fresh), 7)
        self.assertEqual(sum(r["solved"] for r in fresh), 8)
        self.assertEqual(fresh[3]["note"], registry.STABILITY_NOTES["edge_disagreement"])
        self.assertTrue(all(r["review"] == "interactive angle selection" for r in fresh))
        self.assertNotIn("omit this", json.dumps(rows))

    def test_angle_rejects_bad_batches(self):
        for numbers in (range(30,37), range(30,39), range(31,39)):
            with self.assertRaisesRegex(ValueError, "Expected angle"):
                self.angle_fixture(numbers)
        with self.assertRaisesRegex(ValueError, "interactive angle selection"):
            self.angle_fixture(review="interactive recovery")
        with self.assertRaisesRegex(ValueError, "156-run"):
            registry.append_angle([], "unused.zip")

    @unittest.skipUnless((registry.RESULTS.parent / "showcase" / "registry.py").is_file(),
                         "Standalone solver distribution excludes showcase files")
    def test_followup_dashboard(self):
        old, rows = self.followup_fixture()
        path = registry.RESULTS.parent / "showcase" / "registry.py"
        spec = importlib.util.spec_from_file_location("dashboard", path)
        dashboard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dashboard)
        self.assertIn("No repeat runs yet", dashboard.render(old))
        html = dashboard.render(rows)
        self.assertNotIn("@@", html)
        self.assertEqual(html.count('data-batch="validation"'), 24)
        self.assertEqual(html.count('data-batch="followup"'), 12)
        self.assertIn("First try 23/24, solved 24/24", html)
        self.assertIn("First try 11/12, solved 12/12", html)
        self.assertIn("11/12 passed on the first try within 3 seconds", html)
        self.assertIn("3.0 s", html)
        self.assertNotIn("only five specimens per task", html)
        _, stable = self.stability_fixture()
        html = dashboard.render(stable)
        self.assertNotIn("@@", html)
        self.assertEqual(html.count('data-batch="stability"'), 10)
        self.assertIn("First try 9/10, solved 10/10", html)
        self.assertIn("Q8 first try 4/5 (automatic 4/4, interactive review 0/1)", html)
        self.assertIn("Q9 first try 5/5 (interactive angle selection 5/5)", html)
        self.assertIn("only five specimens per task", html)
        self.assertNotIn("omit this", html)
        self.assertNotIn('data-batch="accuracy"', html)
        _, full = self.accuracy_fixture()
        html = dashboard.render(full)
        self.assertNotIn("@@", html)
        self.assertEqual(html.count('data-batch="stability"'), 10)
        self.assertEqual(html.count('data-batch="accuracy"'), 12)
        self.assertIn("Q8 first try 4/4 (automatic 3/3, interactive review 1/1)", html)
        self.assertIn("Q9 first try 5/8 (interactive angle selection 5/8)", html)
        self.assertIn('value="accuracy"', html)
        self.assertNotIn("omit this", html)
        self.assertNotIn('data-batch="angle"', html)
        _, focus = self.angle_fixture()
        html = dashboard.render(focus)
        self.assertNotIn("@@", html)
        self.assertEqual(html.count('data-batch="angle"'), 8)
        self.assertEqual(html.count('data-batch="accuracy"'), 12)
        self.assertIn("Accuracy batch Q9 first try 5/8, angle batch Q9 first try 7/8", html)
        self.assertIn('value="angle"', html)
        self.assertNotIn("omit this", html)


if __name__ == "__main__":
    unittest.main()
