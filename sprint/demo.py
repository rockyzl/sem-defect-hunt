"""Deterministic local camera for exercising the measurement policies.

Only this fixture knows the synthetic geometry. It renders arrays in memory.
"""

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from .profiles import warm


class Synthetic:
    def __init__(
        self,
        *,
        angle_deg=9.0,
        radius_nm=200.0,
        blur_nm=(26.0, 47.0, 25.0),
        pitch_nm=700.0,
        crack_m=(-0.00039, 0.000109),
    ):
        self.angle_deg = angle_deg
        self.radius_nm = radius_nm
        self.blur_nm = blur_nm
        self.pitch_nm = pitch_nm
        self.crack_m = crack_m
        self.controls = {"stageX": 0.0, "stageY": 0.0, "reduced": False}
        self.history = []
        self.native = 0

    def _read(self, cmd):
        self.history.append(cmd.copy())
        self.controls.update(cmd)
        c = self.controls.copy()
        stage = {
            "x": c["stageX"],
            "y": c["stageY"],
            "rot": c["rot"],
            "tilt": c["tilt"],
            "wd": c["wd"],
        }
        r = {
            "stage": stage,
            "mag": c["mag"],
            "pixel": 0.127 / 1024 / c["mag"],
            "detector": c["detector"],
            "focus": c["focus"],
            "charging": False,
            "beam": True,
            "touchAlarm": False,
            "wdMin": 0.002,
            "scan": {"frozen": False},
            "spot": c["spot"],
            "xover": [0.0, 0.0],
            "gunTransmission": math.exp(
                -10 * (c.get("gsX", 0) ** 2 + c.get("gsY", 0) ** 2)
            ),
            "panel": {"apMeta": "5.0 px", "scMeta": "4.0 px"},
        }
        return {"controls": c, "readouts": r}

    def panel(self, cmd):
        return self._read(cmd)

    def preview_series(self, commands):
        # The defocus minimum lies one step above the initial working point.
        y, x = np.indices((192, 256))
        lattice = 110 + 62 * np.cos(x * 0.4) * np.cos(y * 0.4)
        result = []
        for i, cmd in enumerate(commands):
            blur = 0.6 + abs(cmd["focus"] - 0.029930) * 1e5
            image = gaussian_filter(lattice, blur)
            image += np.random.default_rng(i).normal(0, 0.35, image.shape)
            result.append((self._read(cmd), image.astype(np.uint8)))
        return result

    def pad(self, r, width, height):
        step = 1024 // width
        pixel = r["pixel"]
        x = r["stage"]["x"] + (511.5 - step // 2 - np.arange(width) * step) * pixel
        y = r["stage"]["y"] + (383.5 - step // 2 - np.arange(height) * step) * pixel
        dx, dy = x[None, :] - self.crack_m[0], y[:, None] - self.crack_m[1]
        metal = (abs(dx) < 44e-6) & (abs(dy) < 44e-6)
        crack = (abs(dx) < 0.75e-6) & (abs(dy) < 9.0e-6)
        return np.where(metal & ~crack, 205.0, 55.0)

    def corner(self, c):
        y, x = np.indices((192, 256))
        width = 2.4 - c["stigX"] + c["stigY"]

        def edge(t):
            return 4 * (t < 0) + 110 / width * np.exp(-0.5 * (t / width) ** 2)

        return 45 + edge(x - 128) + edge(95 - y)

    def lattice(self, r):
        # Fold each pixel into its nearest unit cell and evaluate a radial template.
        y, x = np.ogrid[:768, :1024]

        def fold(a, k):
            d = (a * r["pixel"] - r["stage"][k]) * 1e9
            return (d + self.pitch_nm / 2) % self.pitch_nm - self.pitch_nm / 2

        radius = np.hypot(fold(x, "x"), fold(y, "y"))
        blur = self.blur_nm[self.native]
        self.native += 1
        return warm("speed").curve(self.radius_nm, self.angle_deg, blur, radius)

    def scan(self, cmd):
        state = self._read(cmd)
        c, r = state["controls"], state["readouts"]
        w, h = map(int, c["res"].split("x"))
        if c["mag"] == 13800:
            a = self.corner(c)
        elif c["mag"] == 31000:
            a = self.lattice(r)
        elif c["hv"] == 4500:
            # A broad lens and a single bright test array at survey scale.
            y, x = np.indices((h, w))
            lens = (x - w * 0.5) ** 2 + (y - h * 0.5) ** 2 < (w * 0.17) ** 2
            block = (abs(x - w * 0.78) < w * 0.023) & (abs(y - h * 0.25) < w * 0.023)
            a = np.where(lens | block, 179.0, 40.0)
        else:
            a = self.pad(r, w, h)
        return state, np.clip(np.rint(a * 257), 0, 65535).astype(np.uint16)
