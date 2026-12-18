"""Optional independent checks on a calibrated single-field decision."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .checks import model, need
from .profiles import profile


@lru_cache(None)
def weights():
    return [model(f"profile-{j}.npz") for j in range(4)]


def features(f, y, kind=0, width=6, weight=0.08):
    p, r, a, b, _q, gain, bias, _err, _ = f.T
    pr = gaussian_filter1d(y, width, axis=1)
    quant = p / 200
    prior = np.round((r + 0.21) / quant) * quant
    grid = np.arange(-125, 80, 2)
    base = r
    if kind in (1, 3, 5, 7, 9, 11):
        base = prior
    if kind in (2, 3):
        pr = (pr - bias[:, None]) / gain[:, None]
    axis = np.arange(y.shape[1]) + 0.5
    x = np.stack([np.interp(R + grid, axis, v) for R, v in zip(base, pr)])
    if kind in (4, 5):
        x = x - x[:, -8:].mean(1)[:, None]
    if kind in (6, 7):
        x = (x - x.mean(1)[:, None]) / x.std(1)[:, None]
    if kind in (8, 9):
        x = np.diff(x, axis=1)
    if kind in (10, 11):
        level = x[:, -12:].mean(1)
        x = x - level[:, None]
        x = x / np.sqrt(np.mean(x * x, axis=1))[:, None]
    u = np.column_stack([(r - 190) / 70, (b - 8) / 17, (a - 9) / 9]) * weight
    return x, u


def apply(model, f, y):
    x, u = features(
        f, y, int(model["kind"]), float(model["width"]), float(model["weight"])
    )
    z = np.column_stack([(x - model["center"]) / model["norm"], u])
    dist = cdist(z, model["inputs"], "sqeuclidean")
    return np.exp(-0.5 * dist / model["length"] ** 2) @ model["alpha"] + 8, np.sqrt(
        dist.min(1)
    )


def forecast(f, y):
    S = [apply(m, f, y) for m in weights()]
    return np.stack([s[0] for s in S], 1), np.stack([s[1] for s in S], 1)


def estimate(a, st, e):
    fit = e["fit"]
    need(
        e["accepted"]
        and not e["thin"]
        and 0.968 <= fit["gain"] <= 1.027
        and abs(fit["bias"]) <= 2.38
        and fit["error"] < 1.02
        and fit["blur_nm"] <= 11
        and 0.7 <= fit["q"],
        "nonstandard appearance",
    )
    sig = (
        profile(a, st["readouts"]["pixel"] * 1e9, period=fit["pitch_nm"])["signal"]
        / 257
    )
    features = np.array(
        [
            [
                fit[k]
                for k in (
                    "pitch_nm",
                    "r_nm",
                    "angle_deg",
                    "blur_nm",
                    "q",
                    "gain",
                    "bias",
                    "error",
                )
            ]
            + [e["raw"]["pitch_nm"]]
        ]
    )
    values, distance = forecast(features, sig[None])
    pred = float(values.mean())
    need(
        np.isfinite(pred)
        and np.ptp(values) < 0.13
        and abs(pred - e["angle"]) < 0.12
        and distance[0, 0] < 0.31
        and 2.89 < pred < 15.18,
        "weak profile agreement",
    )
    return {
        "deg": pred,
        "readings": values[0].tolist(),
        "distances": distance[0].tolist(),
        "radius_nm": fit["r_nm"],
        "pitch_nm": fit["pitch_nm"],
    }


def request_check(a):
    value = a["deg"]
    return bool(
        abs(value - round(value, 1)) >= 0.017
        or np.ptp(a["readings"]) > 0.06
        or value < 4.2
    )


def combine(first, second):
    need(
        first["pitch_nm"] == second["pitch_nm"]
        and abs(first["radius_nm"] - second["radius_nm"]) < 2.5,
        "two fields differ",
    )
    need(abs(first["deg"] - second["deg"]) < 0.195, "angle not repeatable")
    return (first["deg"] + second["deg"]) / 2
