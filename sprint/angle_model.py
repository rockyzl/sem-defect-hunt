"""Kernel regression on radius-aligned profiles from synthetic standards."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .checks import model, need
from .profiles import profile


@lru_cache(None)
def load_model():
    return model("sciencesloop-angles.npz")


GRID = np.arange(-125, 82, 2.0)


def design(summaries, profiles):
    """Follow a continuous fitted wall radius. Smooth over about 1.5 camera pixels."""
    y = gaussian_filter1d(profiles, 6.0, axis=1)
    x = np.arange(y.shape[1]) + 0.5
    _p, r, a, b = summaries[:, :4].T
    curve = np.stack([np.interp(rad + GRID, x, v) for rad, v in zip(r, y)])
    extra = np.column_stack([(r - 190) / 70, (b - 8) / 17, (a - 9) / 9]) * 0.08
    return curve, extra


def predict(model, summaries, profiles):
    curve, extra = design(summaries, profiles)
    X = np.column_stack([(curve - model["center"]) / model["norm"], extra])
    d = cdist(X, model["inputs"], "sqeuclidean")
    return np.exp(-0.5 * d / model["length"] ** 2) @ model["alpha"] + model[
        "offset"
    ], np.sqrt(d.min(axis=1))


def fit_standard(image, pixel, bank, rough):
    """Use the nominal pitch only when the observed spacing supports the reference grid."""
    p = rough["pitch_nm"]
    nominal = round((p + 1.6) / 10.0) * 10.0
    need(600 <= nominal <= 800 and abs(p + 1.6 - nominal) < 3.6, "unknown pitch")
    sig = profile(image, pixel, period=nominal)
    sig["quality"] = rough["q"]
    hit = bank.fit(sig)
    f = np.asarray([[hit[k] for k in ("pitch_nm", "r_nm", "angle_deg", "blur_nm")]])
    need(0.455 < 2 * f[0, 1] / nominal < 0.64, "unknown fill")
    estimate, distance = predict(load_model(), f, (sig["signal"] / 257)[None, :])
    return {"angle": float(estimate[0]), "distance": float(distance[0]), "fit": hit}


def reliable(info):
    a = info["angle"]
    f = info["fit"]
    return bool(
        np.isfinite(a)
        and 2.9 <= a <= 15.15
        and info["distance"] < 0.31
        and f["q"] >= 0.57
        and f["error"] < 2.25
        and 0.89 < f["gain"] < 1.13
        and abs(f["bias"]) < 10.0
        and f["blur_nm"] < (8.0 if a < 5.5 else 12.0)
        and abs(f["angle_deg"] - a) < max(0.23, a * 0.045)
    )
