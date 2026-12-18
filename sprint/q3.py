"""Two-scale BSE crack localization with subpixel and pad grid checks."""

import math

import numpy as np
from scipy import ndimage as nd

from practice import live_controls as lc
from practice import pad_crack
from practice.localize import SURVEY

from .alignment import column
from .checks import Camera, need, scan


def coord(s, p):
    return lc.coordinate(s, list(map(float, p)))


def localize(s, p):
    c = coord(s, p)
    return {"x": c["stageX"], "y": c["stageY"]}


def slot_center(image, hit):
    m = np.array(hit["image_xy"], float)
    tips = np.array(hit["tips_xy"])
    span = hit["span_px"]
    w = hit["width_px"]
    axis = int(abs(tips[0, 1] - tips[1, 1]) > abs(tips[0, 0] - tips[1, 0]))
    plane = image if axis == 0 else image.T
    u, v = m if axis == 0 else m[::-1]
    y0, y1 = round(v - 0.32 * w), round(v + 0.32 * w)
    x0, x1 = round(u - 0.36 * span), round(u + 0.36 * span)
    if min(y0, x0) < 2 or min(x1 - x0, y1 - y0) < 3:
        return m

    def midpoint(line, mid, width):
        # Opposing derivatives have opposite sign for a dark rectangular fissure.
        d = nd.gaussian_filter1d(line / 256, 0.9, order=1)
        window = max(5, min(20, round(0.1 * width)))
        edges = []
        for sign in (-1, 1):
            j = round(mid + sign * width / 2)
            if j - window < 2 or j + window > len(d) - 2:
                return mid
            t = sign * d[j - window : j + window]
            k = int(np.argmax(t)) + j - window
            if sign * d[k] < 6 or abs(j - k) > window - 2:
                return mid
            off = (d[k - 1] - d[k + 1]) / (2 * (d[k - 1] - 2 * d[k] + d[k + 1]) + 1e-11)
            edges.append(k + 0.5 + np.clip(off, -0.5, 0.5))
        return float(np.mean(edges))

    a = midpoint(plane[y0:y1].mean(axis=0), u, span)
    b = midpoint(plane[:, x0:x1].mean(axis=1), v, w)
    if np.hypot(a - u, b - v) > 4:
        return m
    return [a, b] if axis == 0 else [b, a]


def pixel_grid(st, a, n):
    """Map acquired bins to the 1024-column coordinate grid used by the local locators.
    Repetition preserves pixel centres and does not create additional evidence."""
    need(
        st["controls"]["res"] == f"{1024 // n}x{768 // n}"
        and a.shape == (768 // n, 1024 // n),
        "bin shape",
    )
    need(
        math.isclose(
            st["readouts"]["mag"] * st["readouts"]["pixel"] * 1024, 0.127, rel_tol=0.001
        ),
        "scale",
    )
    geom = dict(st, controls=dict(st["controls"], res="1024x768"), native_step=n)
    return geom, a.repeat(n, axis=0).repeat(n, axis=1)


def geometry(st, a, point):
    r, c = st["readouts"], st["controls"]
    need(
        not r["charging"]
        and not any(abs(c[k]) > 1.0e-10 for k in ("rot", "srot", "tilt", "bsX", "bsY")),
        "unaligned raster",
    )
    step = 1024 // a.shape[1]
    need(
        a.shape in ((384, 512), (768, 1024))
        and c["res"] == f"{a.shape[1]}x{a.shape[0]}",
        "unsupported resolution",
    )
    need(
        0 < r["pixel"] < 1e-6 and abs(r["stage"]["wd"] - r["focus"]) < 0.00025,
        "image scale",
    )
    # The public renderer changes field width slightly with objective focus.
    pitch = r["pixel"] * 1e9 * (1 + 25 * (r["stage"]["wd"] - r["focus"]))
    origin = (
        np.array([r["stage"][k] for k in "xy"]) * 1e9
        + (np.array([511.5, 383.5]) - step // 2) * pitch
    )
    p = pitch * step
    uv = (origin - np.array([point[k] for k in "xy"]) * 1e9) / p
    return uv, p, origin


def adjust(a, st, point):
    uv, _p, _origin = geometry(st, a, point)
    orig = np.array([point[k] for k in "xy"]) * 1e9
    pos = orig.copy()
    x, y = map(round, uv)
    need(min(x, y) > 60 and min(a.shape[1] - x, a.shape[0] - y) > 60, "outside pad")
    core = a[y - 55 : y + 56, x - 55 : x + 56].astype("f")
    contrast = np.array([np.ptp(core.mean(axis=k)) for k in [0, 1]]) / 256
    axis = int(np.argmax(contrast))
    need(
        contrast[axis] > 34 and contrast[axis] > 2 * contrast[1 - axis],
        "ambiguous crack direction",
    )
    v = 520000 if axis == 0 else round((orig[1] - 50000) / 100000) * 100000 + 50000
    if abs(orig[axis] - v) < 92:
        pos[axis] = v
    need(math.dist(orig, pos) <= 95, "adjustment exceeds cap")
    return {k: float(v * 1e-9) for k, v in zip("xy", pos)}


def pad(capture):
    st, a = capture(
        dict(SURVEY, spot=5, dwell=2.0e-6, contrast=36, brightness=-9, focus=0.029914)
    )
    hits = pad_crack.candidates(a, st["readouts"]["pixel"] * 1e6)
    options = []
    if len(hits) == 1:
        options.append((hits[0], st))
    if not options:
        for p in [[92, 222], [92, 384], [92, 545], [930, 340]]:
            v = dict(
                mag=440,
                spot=4,
                dwell=2.8e-6,
                contrast=30,
                brightness=-11,
                **coord(st, p),
            )
            s, b = capture(v)
            spots = pad_crack.candidates(b, s["readouts"]["pixel"] * 1e6)
            options.extend((t, s) for t in spots)
            if len(options) == 1 and options[0][0]["contrast_z"] >= 6:
                break
    need(options, "pad not located")
    h, s = max(options, key=lambda item: item[0]["rank_score"])
    zoom = max(1000, min(2100, round(550 * s["controls"]["mag"] / h["span_px"])))
    for z in [zoom, 1300]:
        t, b = capture(
            dict(
                mag=z,
                spot=4,
                dwell=3.5e-6,
                contrast=28,
                brightness=-10,
                **coord(s, h["image_xy"]),
            )
        )
        spots = pad_crack.candidates(b, t["readouts"]["pixel"] * 1e6)
        if len(spots) == 1:
            hit = spots[0]
            if (
                hit["span_px"] >= 20
                and hit["contrast_z"] >= 4
                and all(4 < u < 1020 and 4 < v < 764 for u, v in hit["tips_xy"])
            ):
                return localize(t, slot_center(b, hit))
        if z == 1300:
            break
    raise ValueError("incomplete crack tips")


def measure(camera: Camera, *, align=True):
    """Return a pad crack center in metres. Raise ValueError for unresolved evidence."""
    correction = column(camera.panel) if align else {}
    frames = []

    def capture(command):
        step = 2 if command["mag"] >= 1000 else 1
        command["res"] = f"{1024 // step}x{768 // step}"
        if not frames:
            command.update(correction)
        state, pixels = scan(camera, command)
        need(state["controls"]["detector"] == "bse", "expected BSE")
        if not frames:
            need(
                state["readouts"]["gunTransmission"] > 0.97,
                "source verification failed",
            )
        frames.append((state, pixels))
        return pixel_grid(state, pixels, step) if step == 2 else (state, pixels)

    point = pad(capture)
    state, pixels = frames[-1]
    # The sampled pixel is offset by half a full-resolution pixel in both axes.
    offset = state["readouts"]["pixel"] * 0.5
    point = {axis: float(point[axis] - offset) for axis in "xy"}
    need(
        all(math.isfinite(v) and abs(v) < 0.000601 for v in point.values()),
        "invalid position",
    )
    try:
        adjusted = adjust(pixels, state, point)
        need(
            all(math.isfinite(v) and abs(v) < 0.000601 for v in adjusted.values()),
            "invalid geometry",
        )
    except (ArithmeticError, ValueError, IndexError):
        return point
    return adjusted
