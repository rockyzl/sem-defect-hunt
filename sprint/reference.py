"""Photometric transfer checks with MIT-licensed numeric standards.

See data/reference/LICENSE and data/README.md for provenance.
"""

from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist

from .checks import model, need
from .profiles import profile, warm


def public():
    return warm("public")


@lru_cache(None)
def corrections():
    return model("reference/calibration.npz")


def calibration():
    return corrections()["empirical"]


def empirical(angle, radius, train):
    # A local linear fit permits radius-dependent bias without extrapolating a high-order curve.
    x, r, bias = train.T
    dx = x - angle
    dr = (r - radius) / 50
    w = np.exp(-0.5 * ((dx / 0.84) ** 2 + dr**2))
    need(w.sum() > 6, "sparse angle calibration")
    A = np.column_stack([np.ones(len(dx)), dx, dr])
    for j in range(3):
        beta = np.linalg.solve(
            A.T @ (A * w[:, None]) + np.diag([1e-6, 0.15, 1]), A.T @ (w * bias)
        )
        resid = A @ beta - bias
        w *= np.minimum(1.0, 0.24 / np.maximum(abs(resid), 0.001))
    return float(angle + beta[0])


def check(a, px, n):
    sig = profile(a, px)
    return resolve(sig, n)


def resolve(sig, n):
    lib = public()
    base = lib.fit(sig)
    angle, rad = base["angle_deg"], base["r_nm"]
    need(
        11.5 <= angle <= 16.70
        and 595 <= base["pitch_nm"] <= 805
        and 0.455 <= 2 * rad / base["pitch_nm"] <= 0.645
        and base["error"] < 2.55
        and 0.90 < base["gain"] < 1.4
        and abs(base["bias"]) < 22
        and base["q"] >= 0.56
        and base["blur_nm"] < 23,
        "outside high-angle calibration",
    )
    estimate = empirical(angle, rad, calibration())
    many = lib.fit(sig, "")
    single = lib.fit(sig, "_1p")
    need(
        max(many["error"], single["error"]) < max(2.1, base["error"] * 1.08)
        and max(many["blur_nm"], single["blur_nm"]) < 29
        and abs(many["r_nm"] - rad) < 5
        and abs(single["r_nm"] - rad) < 5,
        "server geometry residual",
    )
    votes = [estimate, many["angle_deg"], single["angle_deg"]]
    need(
        np.ptp(votes) < 0.95 and min(votes) > 10.3 and max(votes) < 15.9,
        "calibration mismatch",
    )
    value = float(np.median(votes))
    return {
        "n": n,
        "raw": angle,
        "radius": rad,
        "pitch": base["pitch_nm"],
        "blur": base["blur_nm"],
        "quality": base["q"],
        "base_error": base["error"],
        "cal_error": float(np.mean([many["error"], single["error"]])),
        "votes": votes,
        "value": value,
    }


def agree(samples):
    for j, b in enumerate(samples):
        for a in samples[:j]:
            if (
                a["n"] == b["n"]
                or abs(a["pitch"] - b["pitch"]) > 3
                or abs(a["radius"] - b["radius"]) > 3
            ):
                continue
            if (
                min(a["blur"], b["blur"]) > 12.5
                or abs(a["value"] - b["value"]) > 0.44
                or abs(a["raw"] - b["raw"]) > 0.62
            ):
                continue
            if (
                sum(c["cal_error"] for c in [a, b])
                >= sum(c["base_error"] for c in [a, b]) * 0.98
            ):
                continue
            value = (a["value"] + b["value"]) / 2
            if not 10.6 <= value <= 15.3:
                continue
            return {
                "kind": "paired",
                "views": [a["n"], b["n"]],
                "value": value,
                "method": "server profile agreement",
            }
    return None


def features(x, params):
    la, lr, lp, lb, lf, lg, phase, _ridge = params
    a, r, p, b, g = x.T
    t = r * 200 / p * 2 * np.pi
    return np.stack(
        [
            a / la,
            r / lr,
            p / lp,
            b / lb,
            (2 * r / p) / lf,
            g / lg,
            phase * np.sin(t),
            phase * np.cos(t),
        ],
        axis=1,
    )


def predict(model, x):
    params, z, beta, coef = model
    t = features(x, params)
    A = np.stack([np.ones(len(x)), (x[:, 0] - 9) / 6, ((x[:, 0] - 9) / 6) ** 2], axis=1)
    return x[:, 0] + A @ coef + np.exp(-0.5 * cdist(t, z, "sqeuclidean")) @ beta


PLAIN = (2.5, 55.0, 10000.0, 15.0, 0.2, 1e9, 0.0, 0.008)

PARAMS = [
    (2.5, 55.0, 10000.0, 12.0, 100.0, 1e9, 0.1, 0.001),
    (2.5, 110.0, 10000.0, 12.0, 100.0, 1e9, 0.1, 0.001),
    (2.5, 55.0, 10000.0, 20.0, 100.0, 1e9, 0.02, 0.001),
]


@lru_cache(None)
def calibrators():
    data = corrections()
    return [
        (params, data[f"features_{i}"], data[f"beta_{i}"], data[f"coef_{i}"])
        for i, params in enumerate([PLAIN, *PARAMS])
    ]


def calibrate(x, models):
    a, r, _p, _b, _g = x
    raw = [float(predict(m, np.array([x]))[0]) for m in models]
    return {
        "standard": empirical(a, r, calibration()),
        "smooth": raw[0],
        "periodic": float(np.mean(raw[1:])),
        "periodic_all": raw[1:],
    }
