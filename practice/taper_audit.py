"""Fixed Q9 boundary comparison on first-attempt images in private archives.

Replay selects and measures the frames before considering submission values.
Verdicts from the entire same run are used only for retrospective assessment.
The report omits submitted values, computed angles and stage coordinates.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import zipfile

import numpy as np
from PIL import Image

if __package__:
    from . import taper_diagnostic
    from .offline_judge import TOLERANCE, MISS
    from .tolerance_intervals import bounds, deviation_range
else:
    import taper_diagnostic
    from offline_judge import TOLERANCE, MISS
    from tolerance_intervals import bounds, deviation_range


METHODS = ("ridges", "falloff", "two_slopes")
LABELS = ("pass", "confirmed_miss", "unknown", "insufficient")


def assess(summary, evidence):
    """Compare a six-decimal candidate with measured verdicts or feasible truths."""
    n = summary["n_sites"]
    if n < 2:
        return dict(n_sites=n, verdict="insufficient", basis="fewer_than_two_sites")
    value = round(summary["median_rad"], 6)
    possible = bounds(evidence, TOLERANCE)
    for observed, feedback in evidence:
        if value == observed:
            label = "pass" if feedback == "correct" else "confirmed_miss"
            return dict(n_sites=n, verdict=label, basis="observed")
    lo, hi = deviation_range(value, possible)
    # bounds() includes closures. Be conservative near a floating point tie.
    if hi < TOLERANCE and not math.isclose(hi, TOLERANCE):
        label = "pass"
    elif lo > TOLERANCE and not math.isclose(lo, TOLERANCE):
        label = "confirmed_miss"
    else:
        label = "unknown"
    return dict(n_sites=n, verdict=label, basis="interval")


def eligible(frame, first):
    if (frame["q"] != 9 or frame["practice_run"] != first["practice_run"]
            or frame["frame"] > first["frame"] or frame["elapsed_s"] > first["client_s"]
            or frame["role"] != "target" or frame["charging"] is not False):
        return False
    controls = frame["controls"]
    return (controls["mag"] >= 100000 and controls["tilt"] == 0
            and controls["detector"].lower() in ("etd", "inlens"))


def compare(z, frames, attempts):
    attempts = sorted(attempts, key=lambda row: row["attempt"])
    if [a["attempt"] for a in attempts] != list(range(1, len(attempts)+1)):
        raise ValueError("Missing or repeated attempt")
    first = attempts[0]
    readings, sites, used = [], {}, []
    for frame in frames:
        if not eligible(frame, first):
            continue
        if frame["frame"] in used:
            raise ValueError("Duplicate frame")
        controls = frame["controls"]
        key = tuple(controls[k] for k in ("stageX", "stageY", "bsX", "bsY"))
        site = sites.setdefault(key, len(sites) + 1)
        data = z.read(frame["file"])
        if hashlib.sha256(data).hexdigest() != frame["sha256"]:
            raise ValueError("Image hash mismatch")
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            a = np.asarray(image, dtype=float)
        reading = taper_diagnostic.single(a, float(frame["pitch_m"]) * 1e6)
        readings.append(dict(site=site, **reading))
        used.append(frame["frame"])
    summaries = taper_diagnostic.summarize(readings)
    evidence = []
    for row in attempts:
        if row["feedback"] not in ("correct", MISS) or row["accepted"] is not (row["feedback"] == "correct"):
            raise ValueError("Invalid Q9 feedback")
        evidence.append((row["answer_SI"]["value"], row["feedback"]))
    return dict(practice_run=first["practice_run"], cutoff_frame=first["frame"],
                frames=sorted(used), sites=len(sites),
                methods={name: assess(summaries[name], evidence) for name in METHODS})


def audit(archives):
    runs = {}
    for path in archives:
        with zipfile.ZipFile(path) as z:
            frames = json.loads(z.read("frames.json"))
            groups = defaultdict(list)
            for row in json.loads(z.read("submissions.json")):
                if row["q"] == 9:
                    groups[row["practice_run"]].append(row)
            for run, attempts in groups.items():
                if run in runs:
                    raise ValueError("Duplicate practice run")
                runs[run] = compare(z, frames, attempts)
    if not runs:
        raise ValueError("No Q9 runs")
    totals = {}
    for method in METHODS:
        counts = Counter(row["methods"][method]["verdict"] for row in runs.values())
        totals[method] = {key: counts[key] for key in LABELS}
    return dict(scope="Retrospective Q9 comparison. Clean, untilted ETD/InLens target frames "
                      "at >=100000x through attempt one. Exact stage and beam shift tuples "
                      "proxy sites. Median per site then across at least two resolved sites.",
                interpretation="Observed means an identical archived submission. Interval "
                               "uses all same-run verdicts including retries. Unknown denotes "
                               "an undecided counterfactual. This is not a prospective score.",
                decimals=6, tolerance=TOLERANCE, summary=totals,
                runs=[runs[k] for k in sorted(runs)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+")
    print(json.dumps(audit(parser.parse_args().archives), indent=2, allow_nan=False))
