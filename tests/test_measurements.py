"""No saved frames or online services are needed for these tests."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from sprint import q3, q9, review
from sprint.demo import Synthetic


class Pad(unittest.TestCase):
    def test_survey_and_binned_detail_follow_the_image(self):
        for target in ((520e-6, 48e-6), (-390e-6, 109e-6)):
            with self.subTest(target=target):
                camera = Synthetic(crack_m=target)
                answer = q3.measure(camera)
                self.assertLess(math.dist([answer["x"], answer["y"]], target), 4e-8)
                self.assertEqual(
                    [c["mag"] for c in camera.history], [10600] * 3 + [100, 2100]
                )
                self.assertEqual(camera.history[-1]["res"], "512x384")
                if target[0] == 520e-6:
                    self.assertAlmostEqual(answer["x"], target[0], places=12)

    def test_unresolved_survey_requests_smaller_fields(self):
        class WeakSurvey(Synthetic):
            def pad(self, r, width, height):
                if r["mag"] == 100:
                    blank = np.zeros((height, width))
                    blank[80:120, 120:160] = 100
                    return blank
                return super().pad(r, width, height)

        camera = WeakSurvey(crack_m=(520e-6, 200e-6))
        answer = q3.measure(camera)
        self.assertIn(440, [c["mag"] for c in camera.history])
        self.assertLess(math.dist([answer["x"], answer["y"]], camera.crack_m), 6e-8)

    def test_charging_and_blank_frames_fail_closed(self):
        class Invalid(Synthetic):
            def scan(self, cmd):
                state, image = super().scan(cmd)
                if self.charge:
                    state["readouts"]["charging"] = True
                else:
                    image.fill(0)
                return state, image

        for charge in (True, False):
            camera = Invalid()
            camera.charge = charge
            with self.assertRaises(ValueError):
                q3.measure(camera)
            self.assertEqual(len(camera.history), 4)


class Pillars(unittest.TestCase):
    def test_locked_hold_and_explicit_review(self):
        camera = Synthetic()
        run = q9.Locked()
        with patch(
            "socket.socket", side_effect=AssertionError("unexpected network use")
        ):
            self.assertIsNone(run.measure(camera))
            self.assertTrue(run.held)
            self.assertNotIn("angle_decision", run.notes)
            self.assertEqual(
                [c["mag"] for c in camera.history[:5]], [100, 13800, 13800, 13800, 100]
            )
            previews = camera.history[5:12]
            q9.guard_commands(previews)
            self.assertEqual(
                [round((c["focus"] - 0.029918) * 1e6) for c in previews],
                [-48, -24, -12, 0, 12, 24, 48],
            )
            self.assertEqual(run.notes["focus_sweep"]["delta_um"], 12)
            native = camera.history[12:]
            self.assertEqual(len(native), 3)
            self.assertEqual(
                [c.get("focus") for c in native], [previews[4]["focus"], None, None]
            )
            self.assertTrue(all(not c["reduced"] for c in native))
            self.assertEqual([c["dwell"] for c in native], [1.3e-6, 2.3e-6, 2.3e-6])
            for state, _ in run.frames:
                self.assertEqual(state["controls"]["focus"], previews[4]["focus"])
            answer = run.review()
        self.assertEqual(len(camera.history), 15)
        self.assertEqual(run.notes["angle_decision"]["views"], [0, 2])
        self.assertAlmostEqual(
            math.degrees(answer["value"]), camera.angle_deg, delta=0.2
        )
        self.assertFalse(run.held)
        with self.assertRaises(ValueError):
            run.review()
        with self.assertRaises(ValueError):
            run.measure(camera)
        self.assertEqual(len(camera.history), 15)

    def test_sharp_fields_can_finish_without_review(self):
        for angle in (7.0, 12.0):
            camera = Synthetic(angle_deg=angle, blur_nm=(4.0, 5.0, 6.0))
            run = q9.Locked()
            result = run.measure(camera)
            self.assertAlmostEqual(math.degrees(result["value"]), angle, delta=0.2)
            self.assertLessEqual(len(run.frames), 2)
            with self.assertRaises(ValueError):
                run.review()

    def test_changed_pixels_prevent_review(self):
        run = q9.Locked()
        self.assertIsNone(run.measure(Synthetic()))
        run.frames[1][1][2, 3] ^= 1
        with self.assertRaisesRegex(ValueError, "held images"):
            run.review()

    def test_no_unique_pair_stays_held(self):
        run = q9.Locked()
        self.assertIsNone(run.measure(Synthetic(blur_nm=(25.0, 26.0, 25.0))))
        with self.assertRaisesRegex(ValueError, "ambiguous pair"):
            run.review()
        self.assertTrue(run.held)
        self.assertNotIn("angle_decision", run.notes)

    def test_disagreeing_estimates_rejected(self):
        run = q9.Locked()
        self.assertIsNone(run.measure(Synthetic()))
        readings, pairs = review.analyse(run.frames)
        readings[2]["local"] += 0.5
        with self.assertRaisesRegex(ValueError, "unstable review"):
            review.decide(readings, pairs)

    def test_repeated_or_missing_preview_rejected_before_native(self):
        class Invalid(Synthetic):
            def preview_series(self, commands):
                frames = super().preview_series(commands)
                if self.short:
                    return frames[:-1]
                frames[2] = (frames[2][0], frames[1][1])
                return frames

        for short in (True, False):
            camera = Invalid()
            camera.short = short
            with self.assertRaisesRegex(ValueError, "preview"):
                q9.Locked().measure(camera)
            self.assertEqual(camera.native, 0)

    def test_focus_drift_stops_acquisition(self):
        class Drifting(Synthetic):
            def scan(self, cmd):
                state, image = super().scan(cmd)
                if self.native == 2:
                    state["controls"]["focus"] += 1e-6
                return state, image

        camera = Drifting()
        with self.assertRaisesRegex(ValueError, "focus changed"):
            q9.Locked().measure(camera)
        self.assertEqual(camera.native, 2)

    def test_repeated_native_image_is_not_independent_evidence(self):
        class Repeated(Synthetic):
            def scan(self, cmd):
                state, image = super().scan(cmd)
                if self.native == 1:
                    self.previous = image
                if self.native == 2:
                    image = self.previous
                return state, image

        with self.assertRaisesRegex(ValueError, "duplicate field"):
            q9.Locked().measure(Repeated())
