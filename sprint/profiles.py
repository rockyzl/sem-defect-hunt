"""Lattice registration, radial averages, and wall profile fitting."""

import math
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .checks import model, need


def parab(a, i):
    return i + 0.5 * (a[i - 1] - a[i + 1]) / (a[i - 1] + a[i + 1] - 2 * a[i] + 1e-30)


def find_pitch(a, px):
    """Autocorrelation of each axis. Select first high periodic peak, subpixel interpolation."""
    # Decimate stripes, preserve physical scale on each correlation axis.
    peaks = []
    for m in (a, a.T):
        x = m[::8].astype(np.float32)
        x -= x.mean(1, keepdims=True)
        size = x.shape[1]
        f = np.fft.rfft(x, n=2 * size)
        corr = np.fft.irfft((abs(f) ** 2).mean(0))[:size]
        energy = np.r_[0, np.cumsum(np.mean(x.astype(np.float64) ** 2, axis=0))]
        corr /= np.sqrt(np.maximum(1.0, energy[:0:-1] * (energy[-1] - energy[:-1])))
        lo = max(4, int(260 / px))
        hi = min(int(885 / px), int(0.69 * size))
        smooth = ndi.gaussian_filter1d(corr, 2.5 / px)
        bins = np.arange(lo, hi)
        need(bins.size > 2, "too few periods")
        hits = bins[
            (smooth[bins + 1] < smooth[bins]) & (smooth[bins - 1] <= smooth[bins])
        ]
        need(len(hits) > 0, "no periodic peak")
        best = hits[np.argmax(smooth[hits])]
        need(smooth[best] > 0.06, "weak lattice")
        k = hits[smooth[hits] > 0.78 * smooth[best]][0]
        p = parab(smooth, k)
        # Average sub-pixel displacements across available lattice periods.
        mass = total = 0.0
        for multiple in range(1, max(2, 1 + int(0.81 * size / p))):
            i = round(multiple * p)
            radius = max(3, int(0.07 * p))
            if i + radius + 1 >= size:
                break
            best = i - radius + int(np.argmax(smooth[i - radius : i + radius + 1]))
            if smooth[best] < 0.62 * smooth[k]:
                continue
            weight = (size - best) * multiple * multiple
            total += weight * parab(smooth, best) / multiple
            mass += weight
        peaks.append(((total / mass if mass else p), float(smooth[k])))
    need(
        abs(peaks[0][0] - peaks[1][0]) < max(2, 0.03 * peaks[0][0]), "anisotropic pitch"
    )
    p = sum(i * w for i, w in peaks) / sum(w for i, w in peaks)
    return float(p), round(min(v[1] for v in peaks), 4)


def profile(a, pixel_nm, period=None):
    px = float(pixel_nm)
    need(a.ndim == 2 and a.dtype == np.uint16 and px > 0, "expected grayscale")
    p, quality = find_pitch(a, px) if period is None else (period / px, 1.0)

    # Estimate the phase of each projection in a common lattice by a complex moment.
    # Remove the offset and account for non-integer periods near the image boundaries.
    def phase(y):
        i = np.arange(len(y))
        basis = np.exp(2j * np.pi * i / p)
        w = np.hanning(len(y))
        b = np.stack([np.ones_like(i), basis.real, basis.imag], axis=1)
        v = np.linalg.solve(b.T @ (w[:, None] * b), b.T @ (w * y))
        return math.atan2(v[2], v[1]) * p / (2 * np.pi)

    h, w = a.shape
    cx = phase(a.mean(axis=0))
    cy = phase(a.mean(axis=1))

    def radii(x, y, stride=1):
        xx = (np.arange(0, w, stride) - x + p / 2) % p - p / 2
        yy = (np.arange(0, h, stride) - y + p / 2) % p - p / 2
        return np.sqrt(yy[:, None] ** 2 + xx**2) * px

    def bucket(d, A):
        idx = d.ravel().astype(np.int32)
        cnt = np.bincount(idx)
        return np.bincount(idx, weights=A.ravel()) / np.maximum(cnt, 1), cnt

    # A donut with an optically dark centre can invert the first harmonic.
    def loss(k):
        d = radii(cx + k * p / 2, cy + k * p / 2, 3)
        m, n = bucket(d, a[::3, ::3])
        return -float(np.sum(n * (m - a[::3, ::3].mean()) ** 2))

    if loss(1) < loss(0):
        cx += p / 2
        cy += p / 2
    d = radii(cx, cy)
    avg, count = bucket(d, a)
    length = round(0.50 * p * px)
    good = np.flatnonzero(count[:length] >= 1)
    curve = np.interp(np.arange(length), good, avg[good])
    return {
        "pitch": p * px,
        "center": [cx % p, cy % p],
        "quality": quality,
        "signal": curve,
    }


class Library:
    def __init__(self, kind="public"):
        self.kind = kind
        self.floor = 45.0 if kind == "extended" else 110.0
        if kind != "public":
            self.own(kind)
            return
        z = model("reference/cone_bank.npz")
        rad = z["rads"] * 1000
        angle = z["cones"]
        r = z["r"]
        bank = z["T"].astype(float) / 257
        # Interpolate in distance from the nominal sidewall. Linear interpolation
        # in raw image radius instead would superpose several shifted ridges.
        self.x = np.arange(-290, 201, dtype=float)
        sub = (rad > 99) & (rad < 295)
        grid = np.empty((sum(sub), len(angle), len(self.x)))
        for i, (a, b) in enumerate(zip(rad[sub], bank[sub])):
            for j, row in enumerate(b):
                keep = np.isfinite(row)
                grid[i, j] = np.interp(self.x + a, r[keep], row[keep])
        # Spline to a compact, regularly sampled manifold for cheap analytic interpolation.
        self.lib = CubicSpline(
            angle, CubicSpline(rad[sub], grid, axis=0)(np.arange(110, 282, 5)), axis=1
        )(np.arange(1.0, 18.01, 0.25)).astype("f4")
        self.initialize()

    def own(self, kind):
        need(kind in ("speed", "extended"), "unknown calibration")
        b = model("sciencesloop-" + kind + ".npz")
        self.x = b["x"]
        self.lib = CubicSpline(
            b["angle"],
            CubicSpline(b["radius"], b["grid"], axis=0)(
                np.arange(self.floor, 282.0, 5)
            ),
            axis=1,
        )(np.arange(1.0, 18.01, 0.25)).astype("f4")
        self.initialize()

    def initialize(self):
        self.xc = np.arange(0.5, 311, 2)
        self.r0 = np.arange(50.0 if self.kind == "extended" else 125.0, 261, 5)
        self.a0 = np.arange(2.0, 16.5, 1)
        rgrid, agrid = np.meshgrid(self.r0, self.a0)
        self.choices = np.stack([rgrid.ravel(), agrid.ravel()], axis=1)
        raw = np.array([self.curve(ra, an, 0, self.xc) for ra, an in self.choices])
        self.templates = np.vstack(
            [gaussian_filter1d(raw, z / 2, axis=1) for z in (3.0, 14.0, 24.0)]
        )
        self.params = np.vstack(
            [
                np.column_stack([self.choices, np.full(len(self.choices), z)])
                for z in (3.0, 14.0, 24.0)
            ]
        )
        self.cal = {}
        if self.kind != "public":
            return
        for suffix in ("", "_1p"):
            self.cal[suffix] = model(
                "reference/cone_server_templates" + suffix + ".npz"
            )

    def curve(self, ra, an, blur, x, correct=None):
        ir = (ra - self.floor) / 5
        ia = (an - 1) * 4
        i = int(ir)
        j = int(ia)
        u = ir - i
        v = ia - j
        a = self.lib[i : i + 2, j : j + 2]
        y = (
            ((1 - u) * (1 - v)) * a[0, 0]
            + ((1 - u) * v) * a[0, 1]
            + (u * (1 - v)) * a[1, 0]
            + (u * v) * a[1, 1]
        )
        if correct is not None:
            cal = self.cal[correct]
            q = max(0.0, min(143.999, (an - 2.6) * 10))
            k = int(q)
            f = q - k

            def delta(idx):
                return cal["D"][idx] + (ra - 1000 * cal["R0"][idx]) * cal["D1"][idx]

            y = y + np.interp(
                self.x, cal["rho"], ((1 - f) * delta(k) + f * delta(k + 1)) / 257
            )
        if blur > 0.1:
            y = gaussian_filter1d(y, blur)
        return np.interp(x - ra, self.x, y)

    def fit(self, record, correct=None):
        data = record["signal"] / 257
        L = min(len(data), 312)
        x = self.xc[self.xc < L - 1]
        obs = np.interp(x, np.arange(len(data)) + 0.5, data)
        M = self.templates[:, : len(x)]
        M0 = M - M.mean(axis=1, keepdims=True)
        den = np.einsum("ij,ij->i", M0, M0)
        gains = (M0 @ obs) / den
        rank = (gains**2) * den
        rank[(gains < 0.3) | (gains > 2.5)] = -1
        if self.kind == "extended":
            ratio = self.params[:, 0] * 2 / record["pitch"]
            rank[(ratio < 0.27) | (ratio > 0.735)] = -1
        need(np.max(rank) > 0, "no physical template match")
        best = int(np.argmax(rank))
        r, a, b = self.params[best]
        y = M[best]
        g = gains[best]
        bias = obs.mean() - g * y.mean()
        w = np.clip(x / 45, 0.15, 1.0) * np.clip((r + 120 - x) / 45, 0.12, 1.0)

        def residual(p):
            pred = self.curve(p[0], p[1], p[2], x, correct)
            return (pred * p[3] + p[4] - obs) * w

        fit = least_squares(
            residual,
            [r, a, b, g, bias],
            bounds=(
                [self.floor + 3.0, 1.2, 0.15, 0.2, -180.0],
                [275.0, 17.6, 45.0, 3.0, 180.0],
            ),
            x_scale=[5.0, 1.0, 5.0, 0.1, 4.0],
            max_nfev=28,
            diff_step=0.0002,
            loss="soft_l1",
            f_scale=2,
        )
        r, a, b, g, bias = fit.x
        return {
            "pitch_nm": round(float(record["pitch"]), 3),
            "r_nm": round(float(r), 3),
            "angle_deg": round(float(a), 5),
            "blur_nm": round(float(b), 3),
            "q": float(record["quality"]),
            "gain": round(float(g), 4),
            "bias": round(float(bias), 4),
            "error": round(float(np.sqrt(np.mean(fit.fun**2))), 4),
        }


@lru_cache(None)
def warm(kind):
    return Library(kind)
