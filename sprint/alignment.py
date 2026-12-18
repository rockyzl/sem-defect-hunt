"""Column correction, corner edge estimation and lattice targeting."""

import math
import re
from functools import lru_cache

import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from practice import live_controls as lc

from .checks import model, need, scan


@lru_cache(None)
def load_model():
    return model("sciencesloop-edges.npz")


CIRCLE = np.array([[1.0, 0.0], [-0.5, math.sqrt(0.75)], [-0.5, -math.sqrt(0.75)]])

OFFSET = 0.46 * CIRCLE


def recover(values, offset):
    return (
        -0.5
        * np.linalg.lstsq(offset - offset.mean(0), values - values.mean(), rcond=None)[
            0
        ]
    )


def correct_panel(states, offset, kind):
    d = []
    for st in states:
        r = st["readouts"]
        val = float(re.search(r"([0-9.]+) px", r["panel"][kind + "Meta"]).group(1))
        alpha = 0.05 * (0.6 + 0.08 * r["spot"]) / (r["stage"]["wd"] * 1000)
        d.append(val * (alpha / 0.135 if kind == "ap" else r["pixel"] * 1e6 / 0.75))
    x, y = recover(np.square(d), offset)
    need(max(abs(x), abs(y)) <= 1, "impossible panel")
    return {kind + "X": round(float(x), 6), kind + "Y": round(float(y), 6)}


def widths(a):
    """Find two complete orthogonal edge transitions without needing exact centring."""
    y, x = a.shape
    result = []
    for z in (
        a[int(0.73 * y) : int(0.94 * y), :].mean(0),
        a[:, int(0.07 * x) : int(0.26 * x)].mean(1)[::-1],
    ):
        c = nd.gaussian_filter1d(z / 257, 0.75)
        g = nd.gaussian_filter1d(z / 257, 1.0, order=1)
        i = round(0.18 * len(z))
        k = int(np.argmax(c[i:-i])) + i
        bg = float(np.median(c[i:-i]))
        peak = c[k] - bg
        steep = np.max(abs(g[k - 9 : k + 9]))
        result.append([1 / max(0.1, steep), 1 / max(0.1, peak), peak, k, float(steep)])
    return np.array(result)


def probes():
    samples = []
    shift = CIRCLE * 0.16
    for (dx, dy), (u, v) in zip(OFFSET, shift):
        settings = dict(
            lc.REFERENCE,
            xover=True,
            mag=10600,
            spot=1,
            hv=1500,
            gtX=0,
            gtY=0,
            gsX=float(u),
            gsY=float(v),
            apX=float(dx),
            apY=float(dy),
            scX=float(dx),
            scY=float(dy),
            stageX=-0.00048,
            stageY=0.00048,
            res="256x192",
            dwell=1e-6,
        )
        samples.append(settings)
    return samples


def column(read):
    shift = CIRCLE * 0.16
    samples = [read(v) for v in probes()]
    r = [v["readouts"] for v in samples]
    g = np.array([p["xover"] for p in r], dtype=float)
    need(
        g.shape == (3, 2) and np.max(np.ptp(g, axis=0)) < 1.0e-5, "crossover not stable"
    )
    trans = np.array([p["gunTransmission"] for p in r])
    need(np.all((trans > 0) & (trans <= 1)), "invalid transmission")
    gx, gy = recover(-0.1 * np.log(trans), shift)
    correction = dict(
        gtX=-float(g[0, 0]),
        gtY=-float(g[0, 1]),
        gsX=float(gx),
        gsY=float(gy),
        **correct_panel(samples, OFFSET, "ap"),
        **correct_panel(samples, OFFSET, "sc"),
    )
    need(max(abs(v) for v in correction.values()) <= 1, "column range")
    return dict(correction, xover=False)


def spread(v):
    """Fit neither a position nor a sharpness to the whole frame if the edge is absent."""
    z = gaussian_filter1d(v, 0.78)
    y = np.arange(len(z))
    mid = len(z) // 2
    sides = [z[5 : mid - 53], z[mid + 53 : -5]]
    L, R = [np.median(x) for x in sides]
    i = int(np.argmax(z[mid - 50 : mid + 51])) + mid - 50
    local = z[i - 12 : i + 13]
    # Recentre the edge by its intensity centroid. The two plateaus may have different brightness.
    line = np.linspace(L, R, len(local))
    w = np.maximum(0, local - line)
    ctr = np.sum(w * np.arange(-12, 13)) / max(1.0, w.sum())
    c = i + np.clip(ctr, -2, 2)
    level = (L + R) / 2
    x = np.arange(-13, 14)
    values = np.interp(x + c, y, z) - np.where(x < 0, L, R)
    grad = np.diff(z[i - 11 : i + 12])
    pos, neg = np.max(grad), -np.min(grad)
    step = np.max(z[i - 3 : i + 4]) - level
    hi = max(6.0, step)
    profile = values / hi
    features = np.r_[
        profile[::2] * 0.23,
        26 / hi,
        (L - R) / 36,
        hi / 85,
        np.log(hi / 55),
        pos / hi,
        neg / hi,
        hi / max(4, pos + neg) * 0.3,
        np.sum(profile) * 0.1,
        np.dot(profile, profile) * 0.1,
    ]
    noise = max(1.0, np.median([np.std(a) for a in sides]))
    return features, np.array([step, noise, abs(ctr), float(i - mid)])


def features(a):
    need(a.shape == (192, 256), "corner sampling")
    a = a.astype(float) / (256 if a.dtype.itemsize > 1 else 1)
    # The top die edge is usually complete before the right edge on the first sweep.
    z = (a[141:188].mean(0), a[:, 5:73].mean(1)[::-1])
    return tuple(map(np.array, zip(*(spread(v) for v in z))))


def design(x, h):
    """Subtract the two axes as well as averaging them. Ignore incomplete edge traces."""
    step, noise, _off, ctr = h.transpose(3, 0, 1, 2)
    good = (step > 13.0) & (step > 3.1 * noise) & (abs(ctr) < 47)
    frac = np.clip(
        step / np.maximum(1.0, np.max(step, axis=2, keepdims=True)), 0.0, 1.0
    )
    w = frac**1.1 * good
    w[(frac < 0.50) & (step < 25.0)] = 0.0
    w /= np.maximum(0.01, w.sum(axis=2, keepdims=True))
    average = np.einsum("nijk,nij->nik", x, w)
    difference = (x[:, :, 0] - x[:, :, 1]) * np.sqrt(w[:, :, 0] * w[:, :, 1])[
        :, :, None
    ]
    return np.concatenate([average, difference], axis=-1).reshape(len(x), -1), w


def predict(model, x, h):
    X, w = design(x, h)
    dist = cdist(X, model["inputs"], "sqeuclidean")
    k = np.exp(-0.5 * dist / model["scale"] ** 2)
    return k @ model["alpha"], np.sqrt(dist.min(1)), w


def estimate(images, model=None):
    x, h = map(np.stack, zip(*(features(a) for a in images)))
    values, distance, w = predict(
        load_model() if model is None else model, x[None], h[None]
    )
    v = values[0]
    need(np.all(w[0].sum(1) > 0.99), "missing two corner edges")
    need(
        np.isfinite(v).all() and 0.20 < np.linalg.norm(v) < 0.94 and distance[0] < 1.6,
        "poor optical match",
    )
    return v, {
        "profile_distance": float(distance[0]),
        "weights": w[0].tolist(),
        "peaks": h[:, :, 0].tolist(),
    }


def find(a):
    step = 1024 // a.shape[1]
    need(
        (step in (1, 2, 4)) and a.shape == (768 // step, 1024 // step),
        "preview geometry",
    )
    v = nd.gaussian_filter(a.astype(np.float32), max(0.74, 2 / step))
    lo, hi = np.percentile(v, [40, 97])
    need(hi - lo > 400, "dim overview")
    picks = []
    for k in (0.5, 0.38, 0.62):
        labels, _n = nd.label(v > lo + (hi - lo) * k)
        positions = []
        for ix, (sy, sx) in enumerate(nd.find_objects(labels), 1):
            w, h = sx.stop - sx.start, sy.stop - sy.start
            if not (
                32 <= w * step <= 65 and 32 <= h * step <= 65 and 0.76 < w / h < 1.31
            ):
                continue
            if np.mean(labels[sy, sx] == ix) < 0.75:
                continue
            x, y = (sx.start + sx.stop) * step / 2, (sy.start + sy.stop) * step / 2
            if not (50 < x < 974 and 50 < y < 718):
                continue
            positions.append([x, y])
        if len(positions) == 1:
            picks.append(positions[0])
    need(len(picks) >= 2 and np.max(np.ptp(picks, axis=0)) <= 9, "unconfirmed lattice")
    x, y = np.median(picks, axis=0)
    return [[float(x - 4), float(y - 4)], [float(x + 4), float(y + 4)]]


def steer(st, p):
    c = st["controls"]
    rr = st["readouts"]
    need(
        all(abs(c[k]) < 1e-12 for k in ["tilt", "rot", "srot", "bsX", "bsY"])
        and rr["mag"] == 100
        and c["detector"] == "bse",
        "preview orientation",
    )
    coords = {
        f"stage{k.upper()}": float(rr["stage"][k] + (mid - v) * rr["pixel"])
        for k, mid, v in zip("xy", (512, 384), p)
    }
    need(max(map(abs, coords.values())) < 600e-6, "preview coordinates")
    return coords


def full_survey(a):
    """Pick an isolated bright square outside the circular lens at 100x."""
    smooth = nd.gaussian_filter(a.astype(float), 2.0)
    candidates = []
    for fraction in (0.52, 0.4, 0.65):
        lo, hi = np.percentile(smooth, [40, 97])
        labels, _n = nd.label(smooth > lo + (hi - lo) * fraction)
        for sy, sx in nd.find_objects(labels):
            w, h = sx.stop - sx.start, sy.stop - sy.start
            if 32 <= w <= 65 and 32 <= h <= 65 and 0.8 < w / h < 1.25:
                x, y = (sx.stop + sx.start - 1) / 2, (sy.stop + sy.start - 1) / 2
                i, j = round(x), round(y)
                contrast = smooth[j - 13 : j + 14, i - 13 : i + 14].mean() - lo
                if (
                    contrast > 0.48 * (hi - lo)
                    and j > 50
                    and i > 50
                    and np.mean(smooth[sy, sx] > lo + (hi - lo) * fraction) > 0.80
                ):
                    candidates.append([x, y])
        if len(candidates) == 1:
            break
        candidates.clear()
    if len(candidates) != 1:
        raise ValueError("Need a single well-resolved test array")
    x, y = candidates[0]
    return [[round(x - 4.5), round(y - 3.5)], [round(x + 4.5), round(y + 3.5)]]


def optics(camera):
    """Read a crossover and three 13,800x corner frames before the Q9 survey."""
    panel = camera.panel(
        dict(
            lc.REFERENCE,
            xover=True,
            mag=100,
            hv=1500,
            spot=1,
            gtX=0,
            gtY=0,
            gsX=0,
            gsY=0,
        )
    )
    cross = panel["readouts"]["xover"]
    need(cross is not None and max(map(abs, cross)) <= 1, "no crossover")
    focus = 29.918e-3
    base = dict(
        lc.REFERENCE,
        stageX=-500e-6,
        stageY=500e-6,
        gtX=-cross[0],
        gtY=-cross[1],
        xover=False,
        mag=13800,
        spot=1,
        dwell=4.5e-6,
        contrast=38,
        brightness=-6,
        detector="etd",
        focus=focus,
        hv=2000,
        res="256x192",
    )
    frames = []
    commands = []
    for (x, y), (u, v) in zip(OFFSET, CIRCLE * 0.063):
        cmd = dict(
            base,
            stigX=float(x),
            stigY=float(y),
            apX=float(x),
            apY=float(y),
            scX=float(x),
            scY=float(y),
            gsX=float(u),
            gsY=float(v),
        )
        state, image = scan(camera, cmd)
        need(state["readouts"]["gunTransmission"] > 0.06, "gun transmission")
        frames.append((state, image))
        commands.append(cmd)
    states, images = map(list, zip(*frames))
    align = {
        **correct_panel(states, OFFSET, "ap"),
        **correct_panel(states, OFFSET, "sc"),
    }
    gs = recover(
        -0.1 * np.log([st["readouts"]["gunTransmission"] for st in states]),
        CIRCLE * 0.063,
    )
    need(np.max(abs(gs)) <= 1, "gun correction")
    edges = np.stack([widths(a) for a in images])
    xy = recover(np.mean(edges[:, :, 1] ** 0.7, axis=1), OFFSET)
    need(np.linalg.norm(xy) > 0.0001, "corner unresolved")
    try:
        stig, _ = estimate(images)
    except ValueError:
        # One stale edge can be remeasured before starting the lattice survey.
        _, images[0] = scan(camera, commands[0])
        stig, _ = estimate(images)
    return dict(
        focus=focus,
        stigX=float(stig[0]),
        stigY=float(stig[1]),
        res="1024x768",
        gsX=float(gs[0]),
        gsY=float(gs[1]),
        **align,
    )


def locate(camera, tune):
    survey = {
        **lc.REFERENCE,
        "stageX": 0.0,
        "stageY": 0.0,
        "mag": 100,
        "spot": 4,
        "hv": 4500,
        "contrast": 50,
        "brightness": 2,
        **tune,
    }
    state, image = scan(camera, dict(survey, res="256x192"))
    try:
        return steer(state, find(image)[0])
    except ValueError:
        state, image = scan(camera, survey)
        return lc.coordinate(state, full_survey(image)[0])
