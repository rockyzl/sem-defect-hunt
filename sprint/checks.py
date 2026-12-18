"""Validation of observations and packaged numerical models."""

import hashlib
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


class Camera(Protocol):
    """An observation source. See docs/MEASUREMENTS.md for the state schema."""

    def panel(self, command: dict) -> dict: ...
    def scan(self, command: dict) -> tuple[dict, np.ndarray]: ...
    def preview_series(self, commands: list[dict]) -> list[tuple[dict, np.ndarray]]: ...


def model(name):
    """Check the packaged archive before loading numeric arrays."""
    path = DATA / name
    manifest = json.loads((DATA / "sha256.json").read_text(encoding="utf-8"))
    need(
        hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name],
        "model integrity: " + name,
    )
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def same(a, b):
    if isinstance(b, (str, bool)):
        return a == b
    return isinstance(a, (int, float)) and math.isclose(
        a, b, abs_tol=2.0e-11, rel_tol=1.0e-6
    )


def verify(a, values):
    r, c = a["readouts"], a["controls"]
    for k, v in values.items():
        need(same(c.get(k), v), "requested " + k)
    need(not r["touchAlarm"] and r["stage"]["wd"] > r["wdMin"], "unsafe stage")
    need(r["beam"] and not r["scan"]["frozen"], "no beam")
    need(same(r["mag"], c["mag"]) and r["detector"] == c["detector"], "stale")
    need(math.isclose(r["pixel"] * r["mag"] * 1024, 0.127, rel_tol=0.002), "pitch")


def scan(camera: Camera, command):
    """Require the requested geometry, complete grayscale pixels and a safe readback."""
    state, image = camera.scan(command.copy())
    verify(state, command)
    r = state["readouts"]
    need(not r["charging"], "charging")
    w, h = map(int, state["controls"]["res"].split("x"))
    need(
        (w, h) in ((1024, 768), (512, 384), (256, 192))
        and image.shape == (h, w)
        and image.dtype == np.uint16
        and np.ptp(image) > 0,
        "bad detector image",
    )
    return state, image
