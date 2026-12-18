"""Review a held set of three native views without collecting additional data."""

from statistics import median

import numpy as np
from scipy.optimize import least_squares

from .angle import view
from .checks import need
from .profiles import profile
from .reference import calibrate, calibrators, public


def inspect(a, st, i):
    c = st["controls"]
    need(
        c["mag"] == 31000
        and c["detector"] == "inlens"
        and not st["readouts"]["charging"],
        "acquisition",
    )
    px = st["readouts"]["pixel"] * 1e9
    e = view(a, px)
    f = e["fit"]
    need(
        not e["thin"] and "distance" in e and f["q"] >= 0.56 and f["error"] < 2.55,
        "unknown lattice",
    )
    keys = ("pitch_nm", "r_nm", "angle_deg", "blur_nm", "q", "gain", "bias", "error")
    feature = [f[k] for k in keys] + [e["raw"]["pitch_nm"]]
    return {
        "i": i,
        "fit": f,
        "e": e,
        "image": a,
        "px": px,
        "xy": np.array([c["stageX"], c["stageY"]]) * 1e6,
        "feature": feature,
    }


def register(pair):
    a, b = pair
    f, g = a["fit"], b["fit"]
    need(
        a["i"] != b["i"]
        and np.max(abs(a["xy"] - b["xy"])) > 4.2
        and not np.array_equal(a["image"], b["image"]),
        "duplicate field",
    )
    need(
        f["pitch_nm"] == g["pitch_nm"]
        and abs(f["r_nm"] - g["r_nm"]) < 2.75
        and abs(a["feature"][-1] - b["feature"][-1]) < 2.8,
        "two geometries",
    )
    # Estimate a shared period by weighted projection onto the lattice family.
    p = float(
        np.average(
            [v["feature"][-1] for v in pair], weights=[v["fit"]["q"] ** 2 for v in pair]
        )
    )
    nominal = round((p + 1.6) / 10) * 10
    need(
        nominal == f["pitch_nm"]
        and abs(p + 1.6 - nominal) < 3.1
        and 600 <= nominal <= 800,
        "pitch",
    )
    # Local standards were collected on the nominal grid. Preserve the measured
    # period for unlabelled server optics instead of forcing the local phase.
    period = p
    signals = [
        profile(t["image"], t["px"], period=period)["signal"] / 257.0 for t in pair
    ]
    return period, signals


def joint(pair, signals, suffix=None):
    lib = public()
    fs = [v["fit"] for v in pair]
    seed = np.array(
        [
            np.median([f["r_nm"] for f in fs]),
            np.median([f["angle_deg"] for f in fs]),
            *[np.clip(f["blur_nm"], 1.0, 35.0) for f in fs],
        ]
    )
    # Variable projection eliminates two independent photometric parameters per view.
    x = np.arange(10.5, min(310, *(len(v) for v in signals)), 2.0)
    obs = [s[10 : 10 + len(x) * 2 : 2] for s in signals]
    win = np.clip(x / 42, 0.20, 1) * np.clip((seed[0] + 120 - x) / 48, 0.1, 1)
    weight = win**2

    def center(y):
        return np.dot(y, weight) / weight.sum()

    def residual(z, return_parameters=False):
        r, angle = z[:2]
        errors = []
        parms = []
        for blur, y in zip(z[2:], obs):
            pred = lib.curve(r, angle, blur, x, suffix)
            h = pred - center(pred)
            gain = np.dot(h * weight, y) / np.dot(h * weight, h)
            offset = center(y) - gain * center(pred)
            errors.append((gain * pred + offset - y) * win)
            parms.append([float(blur), float(gain), float(offset)])
        return parms if return_parameters else np.concatenate(errors)

    result = least_squares(
        residual,
        seed,
        bounds=([seed[0] - 5, 1.5, 0.2, 0.2], [seed[0] + 5, 17.5, 39.0, 39.0]),
        loss="soft_l1",
        f_scale=1.2,
        diff_step=0.00012,
        x_scale=[3.0, 1.0, 5.0, 5.0],
        max_nfev=18,
    )
    return {
        "radius": float(result.x[0]),
        "angle": float(result.x[1]),
        "residual": float(np.mean(result.fun**2) ** 0.5),
        "optics": residual(result.x, True),
    }


def analyse(frames):
    """Fit each of three fields and all three pairs on a shared measured period."""
    need(len(frames) == 3, "three native views required")
    models = calibrators()
    lib = public()
    raw = []
    readings = []
    for i, (st, arr) in enumerate(frames):
        v = inspect(arr, st, i)
        raw.append(v)
        sig = profile(arr, v["px"])
        refs = [lib.fit(sig, key) for key in (None, "", "_1p")]
        corrected = calibrate(
            [refs[0][k] for k in ("angle_deg", "r_nm", "pitch_nm", "blur_nm", "gain")],
            models,
        )
        readings.append(
            {
                "ref": refs,
                "corrected": corrected,
                "local": v["e"]["angle"],
                "xy": v["xy"].tolist(),
            }
        )
    pairs = []
    for i, j in ((0, 2), (0, 1), (1, 2)):
        pair = [raw[i], raw[j]]
        period, signals = register(pair)
        fits = [joint(pair, signals, key) for key in (None, "", "_1p")]
        a = fits[0]
        corrected = calibrate(
            [a["angle"], a["radius"], period, *np.mean(a["optics"], axis=0)[:2]], models
        )
        pairs.append(
            {"views": [i, j], "fit": fits, "period": period, "corrected": corrected}
        )
    return readings, pairs


def decide(readings, pairs):
    """The reviewed case has an unresolved middle field and two compatible outer fields."""
    need(
        len(readings) == len(pairs) == 3 and all(len(x["fit"]) == 3 for x in pairs),
        "missing fit",
    )
    best = min(pairs, key=lambda x: min(v["residual"] for v in x["fit"]))
    need(
        best["views"] == [0, 2]
        and all(
            min(f["residual"] for f in p["fit"])
            > 2 * max(f["residual"] for f in best["fit"])
            for p in pairs
            if p != best
        ),
        "ambiguous pair",
    )
    a, b, c = readings
    need(
        max(abs(x - y) for x, y in zip(a["xy"], c["xy"])) > 4.2
        and abs(a["ref"][0]["pitch_nm"] - c["ref"][0]["pitch_nm"]) < 1
        and abs(a["ref"][0]["r_nm"] - c["ref"][0]["r_nm"]) < 2
        and b["ref"][0]["blur_nm"] > 40,
        "incompatible views",
    )
    fits = best["fit"]
    fit = min(fits, key=lambda x: x["residual"])
    need(
        fit["residual"] < 0.7 and np.ptp([v["angle"] for v in fits]) < 0.4,
        "joint fit uncertain",
    )
    votes = [a["local"], c["local"], fit["angle"], c["corrected"]["standard"]]
    value = median(votes)
    need(np.ptp(votes) < 0.15 and 2.85 <= value <= 15.35, "unstable review")
    sensitivity = [
        *votes,
        *[v["angle"] for v in fits],
        *[x["angle_deg"] for x in c["ref"]],
        best["corrected"]["standard"],
        best["corrected"]["periodic"],
    ]
    need(
        all(v > 0 and abs(round(value, 1) / v - 1) < 0.07 for v in sensitivity),
        "tolerance uncertainty",
    )
    return {
        "kind": "paired",
        "method": "optical review",
        "views": best["views"],
        "value": value,
        "votes": votes,
        "sensitivity": sensitivity,
    }


def review(frames):
    return decide(*analyse(frames))
