"""Sequential angle decision with single-field and paired evidence tests."""

import hashlib

import numpy as np

from .angle_model import fit_standard, reliable
from .checks import need
from .profiles import profile, warm
from .reference import agree, calibration, check, empirical, public

FIELDS = ((0, 0), (5.4, -3.5), (-5.6, 1))


def view(img, px):
    sig = profile(img, px)
    pitch = sig["pitch"]
    thin = pitch < 580
    lib = warm("extended" if thin else "speed")
    rough = lib.fit(sig)
    if not thin and rough["r_nm"] < 124:
        thin = True
        rough = warm("extended").fit(sig)
    if thin:
        ratio = 2 * rough["r_nm"] / pitch
        need(290 < pitch < 820 and 0.29 <= ratio <= 0.705, "unrecognized small lattice")
    record = {"raw": rough, "thin": thin, "accepted": False}
    if not thin:
        try:
            record.update(fit_standard(img, px, lib, rough))
        except ValueError:
            pass
    if "angle" in record:
        record["accepted"] = reliable(record)
    else:
        record.update(angle=rough["angle_deg"], fit=rough)
    return record


def measured(info):
    f = info["fit"]
    numeric = info["angle"]
    # Reject a dataset-shift outlier, where a weak match to one profile is not a validation.
    need(
        2.62 <= numeric <= 15.55
        and 0.56 <= f["q"]
        and f["error"] <= 2.55
        and 0.75 < f["gain"] < 1.32
        and info.get("distance", 0) < 0.37,
        "profile incompatible with standards",
    )
    return (f["angle_deg"] + info["raw"]["angle_deg"]) / 2.0


def conclude(info):
    """For moderate brightness shifts retain the physical fit as an independent check."""
    raw = measured(info)
    f = info["fit"]
    domain = f["gain"] < 0.972 or f["gain"] > 1.03 or abs(f["bias"]) > 2.4
    return float((0.54 * info["angle"] + 0.46 * raw) if domain else info["angle"])


def decide(entries):
    for item in entries:
        if item["accepted"]:
            value = conclude(item)
            return {"value": value, "views": [item["n"]], "kind": "calibrated"}
    reviewed = []
    for item in entries:
        try:
            baseline = measured(item)
        except ValueError:
            continue
        f = item["fit"]
        if f["blur_nm"] > 10 or abs(item["angle"] - baseline) > max(
            0.72, 0.10 * baseline
        ):
            continue
        # Frames close to the calibrated profile but from a different rendering backend
        # must agree in two independent fields after accounting for photometric drift.
        reviewed.append((item, conclude(item)))
    for j, (a, x) in enumerate(reviewed):
        for b, y in reviewed[:j]:
            m, n = a["fit"], b["fit"]
            consistent = abs(x - y) < max(0.16, 0.025 * min(x, y)) and abs(
                m["angle_deg"] - n["angle_deg"]
            ) < max(0.17, 0.032 * min(x, y))
            compatible = (
                abs(m["pitch_nm"] - n["pitch_nm"]) < 4
                and abs(m["r_nm"] - n["r_nm"]) < 3
            )
            if not (consistent and compatible):
                continue
            value = (x + y) / 2.0
            if value < 5.6 and max(m["blur_nm"], n["blur_nm"]) > 7:
                continue
            return {"value": value, "views": [a["n"], b["n"]], "kind": "paired"}
    return None


def next_move(entries):
    if not entries:
        return 0.0, 0.0
    good = [v for v in entries if "fit" in v]
    if not good:
        return 0.0, 0.0
    best = min(good, key=lambda g: g["fit"]["blur_nm"] + 0.8 * g["fit"]["error"])
    blur = best["fit"]["blur_nm"]
    if len(entries) == 1 and blur < 7.8:
        return 0.0, 0.0
    # At most two follow-ups are permitted after the initial locked view.
    probes = [v for v in good if v["shift"] != [0.0, 0.0]]
    return [(0.145, 0.0), (0.0, 0.145)][len(probes)]


def read_middle(capture, notes):
    checks = notes["mid_checks"] = []
    rejects = notes["mid_rejects"] = []
    entries = notes["angle_views"] = []
    field_checks = notes["reference_checks"] = []
    pending = False
    for i in range(len(FIELDS)):
        u, v = next_move(entries)
        a, px, xy = capture(i, u, v)
        try:
            e = view(a, px)
        except (ArithmeticError, ValueError):
            if entries:
                raise ValueError("inconsistent lattice")
            if i >= 1:
                raise ValueError("lattice absent")
            continue
        e.update(n=i, shift=[u, v])
        entries.append(e)
        notes["fits"] = [r["raw"] for r in entries]
        standard = decide(entries)
        if e["raw"]["angle_deg"] >= 11.4 and not e["thin"]:
            try:
                test = check(a, px, i)
            except (ValueError, ArithmeticError, IndexError):
                test = None
            if test:
                field_checks.append(test)
                # Both references must explain the image better than the uncorrected forward model.
                if (
                    test["cal_error"] < 0.96 * test["base_error"]
                    and test["raw"] - test["value"] > 0.22
                ):
                    pending = True
        decision = None
        if pending:
            supporting = [
                r
                for r in field_checks
                if r["cal_error"] < r["base_error"] and r["raw"] - r["value"] > 0.16
            ]
            dual = agree(supporting)
            if dual:
                votes = [r["votes"] for r in supporting if r["n"] in dual["views"]]
                need(len(votes) == 2, "two distinct fields")
                value = float(np.mean(votes))
                need(
                    abs(value - dual["value"]) < 0.25 and 10.5 <= value <= 15.35,
                    "transfer inconsistency",
                )
                decision = dict(dual, value=value)
        else:
            decision = standard
        if decision is None and all(
            not v["thin"] and 5.95 < v["raw"]["angle_deg"] < 11.3 for v in entries
        ):
            try:
                checks.append(evidence(e, a, px, xy))
            except (ValueError, ArithmeticError, IndexError) as exc:
                rejects.append({"n": i, "why": str(exc)})
            decision = paired(checks)
        if decision:
            need(2.85 <= decision["value"] <= 15.35, "unsupported angle")
            notes.update(
                best_raw_deg=decision["value"], angle_decision=decision, review=False
            )
            return round(decision["value"], 1)
    raise ViewLimit("native view limit")


class ViewLimit(ValueError):
    """No more full-resolution images can be requested."""


def evidence(entry, image, px, xy):
    """Compare two corrected radial models and a local empirical estimate on a measured lattice."""
    f, raw = entry["fit"], entry["raw"]
    need(
        not entry["thin"]
        and 6.25 <= measured(entry) <= 10.95
        and 6.25 <= entry["angle"] <= 10.95
        and entry.get("distance", 1) < 0.25
        and f["q"] >= 0.69
        and f["error"] < 1.75
        and 0.88 < f["gain"] < 1.15
        and abs(f["bias"]) < 11
        and f["blur_nm"] <= 22
        and abs(entry["angle"] - f["angle_deg"]) < 0.52,
        "middle profile",
    )
    need(image.shape == (768, 1024) and 3.96 < px < 4.05, "scale")
    sig = profile(image, px)
    lib = public()
    model = lib.fit(sig)
    r, p = model["r_nm"], model["pitch_nm"]
    need(
        595 < p < 805
        and 0.46 < 2 * r / p < 0.635
        and abs(p + 1.6 - f["pitch_nm"]) < 3.6
        and abs(r - f["r_nm"]) < 2
        and 6.25 < model["angle_deg"] < 11
        and model["blur_nm"] <= 22
        and model["error"] < 1.85
        and 0.90 < model["gain"] < 1.4
        and abs(model["bias"]) < 20,
        "reference geometry",
    )
    refs = [lib.fit(sig, key) for key in ("", "_1p")]
    need(
        all(
            z["error"] < min(1.2, 0.90 * model["error"])
            and abs(z["r_nm"] - r) < 1.4
            and abs(z["blur_nm"] - model["blur_nm"]) < 4
            for z in refs
        ),
        "reference residual",
    )
    votes = [
        empirical(model["angle_deg"], r, calibration()),
        *[z["angle_deg"] for z in refs],
        entry["angle"],
    ]
    value = float(np.median(votes))
    need(
        min(votes) > 6.1
        and max(votes) < 11.15
        and np.ptp(votes) < 0.50
        and abs(votes[1] - votes[2]) < 0.27
        and abs(value - raw["angle_deg"]) < 0.60,
        "vote spread",
    )
    return {
        "n": entry["n"],
        "xy": list(xy),
        "fingerprint": hashlib.sha256(image.tobytes()).hexdigest(),
        "pitch": p,
        "nominal": f["pitch_nm"],
        "radius": r,
        "blur": model["blur_nm"],
        "quality": f["q"],
        "base_error": model["error"],
        "residuals": [z["error"] for z in refs],
        "raw": raw["angle_deg"],
        "votes": votes,
        "value": value,
    }


def paired(items):
    for j, b in enumerate(items):
        for a in items[:j]:
            # At 31k a complete field spans 4.10 x 3.08 micrometres.
            if (
                a["n"] == b["n"]
                or a["fingerprint"] == b["fingerprint"]
                or max(abs(x - y) for x, y in zip(a["xy"], b["xy"])) < 4.2
                or a["nominal"] != b["nominal"]
                or abs(a["pitch"] - b["pitch"]) > 2.8
                or abs(a["radius"] - b["radius"]) > 2.1
                or min(a["blur"], b["blur"]) > 18.5
                or abs(a["raw"] - b["raw"]) > 0.40
                or abs(a["value"] - b["value"]) > 0.24
                or max(abs(x - y) for x, y in zip(a["votes"], b["votes"])) > 0.39
            ):
                continue
            # The two template corrections share a bank. Require agreement with
            # the independent nominal-grid model across fields, even if those
            # two correlated corrections are both individually repeatable.
            discrepancy = [z["votes"][-1] - np.median(z["votes"][:3]) for z in (a, b)]
            if abs(np.mean(discrepancy)) > 0.25:
                continue
            return {
                "kind": "paired",
                "method": "mid profile residuals",
                "views": [a["n"], b["n"]],
                "value": (a["value"] + b["value"]) / 2,
            }
    return None
