"""Offline Q9 boundary sensitivity. Run on ../SEM_Five_Task_Evidence.zip.

These definitions reuse the same frame and are correlated. Comparing their
results tests sensitivity to the boundary convention, without selecting an
answer or providing independent geometric calibration.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from statistics import median
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

if __package__:
    from . import ridge_pair, rim_falloff, taper
else:
    import ridge_pair, rim_falloff, taper


def single(image, pitch):
    blurred = ndimage.gaussian_filter(image, 2)
    low, high = np.percentile(blurred, [10, 95])
    spread = high - low
    centers = list(taper._tops(blurred, low + .4 * spread)) if spread > 0 else []
    slopes = None
    if len(centers) == 1:
        # Retain the array estimator's sector tests and image boundary. A lone
        # pillar has no observed neighbor to further limit its profile length.
        slopes = taper._pillar(image, centers[0], np.inf, spread, pitch)
    return dict(ridges=ridge_pair.estimate(image, pitch)["angle_rad"],
                falloff=rim_falloff.measure(image, pitch)["angle_rad"],
                two_slopes=slopes["angle_rad"] if slopes else None)


def summarize(frames):
    result = {}
    for name in ("ridges", "falloff", "two_slopes"):
        groups = defaultdict(list)
        for frame in frames:
            if frame.get(name) is not None:
                groups[frame["site"]].append(frame[name])
        values = [median(group) for group in groups.values()]
        result[name] = dict(n_sites=len(values), median_rad=median(values) if values else None)
    return result


def diagnose(archive):
    runs = defaultdict(list)
    sites = defaultdict(dict)
    with zipfile.ZipFile(archive) as z:
        for frame in json.loads(z.read("frames.json")):
            if frame["q"] != 9 or frame["role"] != "target":
                continue
            run = frame["practice_run"]
            controls = frame["controls"]
            if (controls["detector"].lower() != "inlens" or controls["tilt"] != 0
                    or controls["mag"] < 60000):
                continue
            data = z.read(frame["file"])
            if hashlib.sha256(data).hexdigest() != frame["sha256"]:
                raise ValueError("Image hash mismatch")
            with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
                a = np.asarray(image, dtype=float)
            pitch = float(frame["pitch_m"]) * 1e6
            row = dict(frame=frame["frame"], mag=controls["mag"])
            if row["mag"] < 100000:
                result = taper.estimate(a, pitch)
                row.update(array=result["angle_rad"], reason=result["diagnostics"]["reason"])
            else:
                # Retain only an anonymous site number. Refocusing a pillar
                # gives it another observation, never another vote.
                key = tuple(controls[k] for k in ("stageX", "stageY", "bsX", "bsY"))
                row["site"] = sites[run].setdefault(key, len(sites[run]) + 1)
                row.update(single(a, pitch))
            runs[run].append(row)
    if not runs:
        raise ValueError("No eligible Q9 frames")
    return dict(scope="Offline boundary sensitivity on untilted InLens target frames. "
                      "Shared signal and possible shared bias. Null means unresolved.",
                runs=[dict(practice_run=run, summary=summarize(rows), frames=rows)
                      for run, rows in sorted(runs.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    print(json.dumps(diagnose(parser.parse_args().archive), indent=2, allow_nan=False))
