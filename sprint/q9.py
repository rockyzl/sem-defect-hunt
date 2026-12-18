"""Seven-step focus lock and bounded acquisition of native pillar fields."""

import hashlib
import math
from copy import deepcopy

import numpy as np
from scipy.ndimage import gaussian_filter

from . import alignment, angle, ensemble
from .checks import Camera, need, same, scan, verify
from .review import review

STEPS = (-48, -24, -12, 0, 12, 24, 48)


def guard_commands(cmds):
    need(len(cmds) == 7, "seven previews")
    base = cmds[3]
    need(0.0295 < base["focus"] < 0.0305, "unexpected working point")
    for c, d in zip(cmds, STEPS):
        need(
            c == dict(base, focus=base["focus"] + d * 1.0e-6)
            and c["rsize"] == 25
            and c["reduced"] is True
            and c["mag"] == 31000
            and c["detector"] == "inlens"
            and c["res"] == "1024x768"
            and c["dwell"] == 1.3e-6,
            "invalid sweep command",
        )


class Box:
    """Accept exactly this command's fresh central rows. No filling from older images."""

    def __init__(self, cmd, start, last):
        verify(last, cmd)
        rr = last["readouts"]
        need(
            not rr["charging"]
            and not rr["scan"]["frozen"]
            and rr["t"] - start >= rr["frameTime"] - 1.0e-6,
            "scan incomplete",
        )
        self.cmd = cmd
        self.start = start
        self.stop = rr["t"]
        self.last = start
        self.hit = np.zeros(192, bool)
        self.pixels = np.empty((192, 256), np.uint8)
        n = int(rr["scan"]["progress"] * 192)
        f = rr["scan"]["frame"]
        self.expected = (f, 288 + n) if n else (f - 1, 480)
        self.tail = None
        self.size = 0

    def put(self, h, raw):
        need(
            self.start < h["t"] <= self.stop + 1.0e-7 and h["t"] >= self.last,
            "stale or future preview",
        )
        self.last = h["t"]
        st = h["settings"]
        need(
            all(
                same(st.get(k), self.cmd[k])
                for k in (
                    "mag",
                    "detector",
                    "stageX",
                    "stageY",
                    "focus",
                    "spot",
                    "hv",
                    "contrast",
                    "brightness",
                    "dwell",
                )
            )
            and not st.get("capture")
            and not st.get("tv"),
            "wrong preview label",
        )
        i = h["row0"] - 288
        n = h["rows"]
        need(
            h["col0"] == 384
            and h["width"] == 256
            and h.get("depth", h.get("bits")) == 8
            and h.get("step", 1) == 1
            and 0 <= i < i + n <= 192
            and len(raw) == n * 256,
            "preview bounds",
        )
        need(
            self.tail is None
            or (h["frame"], h["row0"])
            == ((self.tail[0] + 1, 288) if self.tail[1] == 480 else self.tail),
            "missing or repeated preview rows",
        )
        self.pixels[i : i + n] = np.frombuffer(raw, np.uint8).reshape(n, 256)
        self.hit[i : i + n] = True
        self.tail = h["frame"], h["row0"] + n
        self.size += len(raw)

    def complete(self):
        return (
            self.last >= self.stop - 1.0e-7
            and self.tail == self.expected
            and self.hit.all()
        )

    def finish(self):
        need(self.complete() and np.ptp(self.pixels) > 0, "no complete preview")
        return self.pixels


def sharp(a):
    dy, dx = np.gradient(gaussian_filter(a.astype(np.float32), 1.35))
    return float(np.mean((dx**2 + dy**2)[5:-5, 5:-5]))


def sweep(camera, base):
    commands = [dict(base, focus=base["focus"] + delta * 1e-6) for delta in STEPS]
    guard_commands(commands)
    previews = camera.preview_series([c.copy() for c in commands])
    need(len(previews) == 7, "preview count")
    scores = []
    seen = set()
    for cmd, (state, image) in zip(commands, previews, strict=True):
        verify(state, cmd)
        need(
            not state["readouts"]["charging"]
            and image.shape == (192, 256)
            and image.dtype == np.uint8
            and np.ptp(image) > 0,
            "bad preview",
        )
        seen.add(image.tobytes())
        scores.append(sharp(image))
    need(len(seen) == 7, "identical previews")
    best = int(np.argmax(scores))
    return commands[best]["focus"], {
        "best": best,
        "delta_um": STEPS[best],
        "sharp": scores,
    }


def result(decision):
    """Only verifiable measurements become candidates. Convert degrees once."""
    need(
        decision["kind"] in ("paired", "calibrated")
        and decision["views"]
        and 2.85 <= decision["value"] <= 15.35,
        "unverified angle",
    )
    return {"value": math.radians(round(decision["value"], 1))}


class Locked:
    """One sweep per instance. A held measurement can be reviewed without a camera."""

    def __init__(self):
        self.frames = []
        self.notes = {}
        self.held = False

    def measure(self, camera: Camera, *, tune=None, site=None):
        """Run from panel readings or start with a prealigned field in metres."""
        need(not self.notes, "duplicate focus pass")
        if tune is None:
            tune = alignment.optics(camera)
        if site is None:
            site = alignment.locate(camera, tune)
        base = {
            **tune,
            **site,
            "mag": 31000,
            "detector": "inlens",
            "spot": 1,
            "hv": 1000,
            "contrast": 7,
            "brightness": -16,
            "res": "1024x768",
            "dwell": 1.3e-6,
        }
        self.notes["focus_sweep"] = None
        focus, report = sweep(camera, dict(base, reduced=True, rsize=25))
        self.notes["focus_sweep"] = report
        first = dict(
            base,
            stageX=base["stageX"] - 6.2e-6,
            stageY=base["stageY"] + 8.4e-6,
            focus=focus,
            reduced=False,
        )

        def acquire(cmd):
            need(len(self.frames) < 3, "native view limit")
            if self.frames:
                cmd.pop("focus", None)
            for st, _ in self.frames:
                need(
                    max(abs(cmd[k] - st["controls"][k]) for k in ("stageX", "stageY"))
                    > 4.15e-6,
                    "reused field",
                )
            st, image = scan(camera, cmd)
            need(
                abs(st["controls"]["focus"] - focus) < 1e-11
                and not st["controls"]["reduced"],
                "focus changed",
            )
            need(
                all(not np.array_equal(image, a) for _, a in self.frames),
                "duplicate field image",
            )
            # Some cameras reuse the same state dictionary or pixel buffer on every call.
            self.frames.append((deepcopy(st), image.copy()))
            return st, image

        def capture(i, u, v):
            x, y = angle.FIELDS[i]
            cmd = dict(
                first,
                stageX=first["stageX"] + x * 1e-6,
                stageY=first["stageY"] + y * 1e-6,
                stigX=tune["stigX"] + u,
                stigY=tune["stigY"] + v,
                dwell=2.3e-6 if i else 1.3e-6,
            )
            need(max(abs(cmd["stigX"]), abs(cmd["stigY"])) <= 1, "optical range")
            st, image = acquire(cmd)
            r = st["readouts"]
            return image, r["pixel"] * 1e9, [r["stage"][k] * 1e6 for k in "xy"]

        try:
            angle.read_middle(capture, self.notes)
        except angle.ViewLimit:
            self.held = True
            self._held_evidence = self._evidence()
            return None
        original = self.notes["angle_decision"]
        if original["kind"] == "calibrated" and original["views"] == [0]:
            self._check_single(acquire, first, original)
        return result(self.notes["angle_decision"])

    def _check_single(self, acquire, first, original):
        state, image = self.frames[0]
        try:
            primary = ensemble.estimate(image, state, self.notes["angle_views"][0])
        except ValueError:
            return
        value = primary["deg"]
        views = [0]
        if ensemble.request_check(primary):
            state, image = acquire(
                dict(
                    first,
                    stageX=first["stageX"] + 6.2e-6,
                    stageY=first["stageY"] - 4.2e-6,
                    dwell=2.7e-6,
                )
            )
            try:
                hit = angle.view(image, state["readouts"]["pixel"] * 1e9)
                value = ensemble.combine(primary, ensemble.estimate(image, state, hit))
                views.append(1)
            except (ValueError, ArithmeticError, IndexError):
                return
        if abs(round(value, 1) - round(original["value"], 1)) <= 0.100001:
            self.notes["angle_decision"] = {
                "kind": "paired" if len(views) > 1 else "calibrated",
                "views": views,
                "value": value,
            }

    def _evidence(self):
        return [
            (
                tuple(
                    st["controls"][k]
                    for k in ("focus", "stageX", "stageY", "mag", "detector")
                ),
                st["readouts"]["pixel"],
                image.dtype,
                image.shape,
                hashlib.sha256(image).digest(),
            )
            for st, image in self.frames
        ]

    def review(self):
        """Run the optical evidence checks only after the automatic view limit."""
        need(self.held and len(self.frames) == 3, "no held three-view measurement")
        need(self._evidence() == self._held_evidence, "held images or settings changed")
        decision = review(self.frames)
        candidate = result(decision)
        self.notes["angle_decision"] = decision
        self.held = False
        return candidate
