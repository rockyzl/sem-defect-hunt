"""Paired offline Q9 stress test. Run directly to print the JSON report.

Each physical design is imaged with and without a hypothetical differential
detector offset. Independent noise repeats measure stability at fixed geometry
and focus. Both estimators see only the image and calibrated pixel pitch.
"""
import json
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit

if __package__:
    from . import ridge_pair, rim_falloff
else:
    import ridge_pair, rim_falloff


SEED = 37129
TOLERANCE = .10
REPEAT_LIMIT = .02
METHODS = {"ridge_pair": ridge_pair.estimate, "rim_falloff": rim_falloff.measure}


def designs():
    rng = np.random.default_rng(SEED)
    # Focus blur (nm) and additive noise (detector units) span three regimes.
    for i, angle in enumerate((.055, .092, .14, .20)):
        for j, profile in enumerate(("double_peak", "diffuse_wall")):
            for k, (blur, noise) in enumerate(((1., 3.), (2.4, 9.), (5., 15.))):
                params = dict(design=6*i + 3*j + k, angle_rad=angle, profile=profile,
                              top_nm=round(rng.uniform(85, 155), 2),
                              pitch_nm=round(rng.uniform(.95, 1.4), 3),
                              blur_nm=blur, noise_sd=noise)
                # Keep the offset, geometry and noise seeds paired across conditions.
                delta = (-1)**(i+j+k) * round(rng.uniform(6, 14), 2)
                for shift in (0., delta):
                    yield dict(**params, differential_shift_nm=shift)


def render(case, repeat):
    """Both visible annuli shift by half the differential in opposite directions."""
    pitch = case["pitch_nm"]
    width = 600 * math.tan(case["angle_rad"])
    radius = case["top_nm"]
    size = math.ceil(2 * (radius + width + 55) / pitch)
    y, x = np.indices((size, size), dtype=float)
    x -= .507 * size
    y -= .492 * size
    theta = np.arctan2(y, x)
    # Mild common faceting preserves the physical radius difference.
    r = np.hypot(y, x) * pitch - radius - 1.8 * np.cos(9 * theta)
    shift = case["differential_shift_nm"] / 2
    top = r + shift
    base = r - width - shift
    signal = 85 * np.exp(-.5 * (top / 5.)**2)
    if case["profile"] == "double_peak":
        signal += 32 * np.exp(-.5 * (base / 3.)**2)
        signal += 27 * expit((top + 8) / 2) * expit((-base - 6) / 3)
    else:
        signal += 36 * expit((top + 8) / 2) * expit(-base / 2)
    signal *= 1 + .12 * np.cos(theta + case["design"])
    frame = 58 + gaussian_filter(signal, case["blur_nm"] / pitch)
    noise = np.random.default_rng([SEED, case["design"], repeat])
    return frame + noise.normal(0, case["noise_sd"], frame.shape)


def counts(rows, method):
    """Score each frame. Repeatability uses only pairs with two answers."""
    total = 2 * len(rows)
    answered = passed = complete = stable = stable_wrong = 0
    for row in rows:
        answers = [x for x in row[method] if x is not None]
        good = sum(abs(x - row["angle_rad"]) <= TOLERANCE * row["angle_rad"] for x in answers)
        answered += len(answers)
        passed += good
        if len(answers) == 2:
            complete += 1
            if abs(answers[0] - answers[1]) <= REPEAT_LIMIT * sum(answers) / 2:
                stable += 1
                stable_wrong += int(good == 0)
    return dict(frames=total, answered=answered, passed=passed, failed=answered - passed,
                abstained=total - answered, answered_pairs=complete, stable_pairs=stable,
                stable_wrong_pairs=stable_wrong)


def benchmark():
    rows = []
    for case in designs():
        row = dict(case, **{name: [] for name in METHODS})
        for repeat in range(2):
            image = render(case, repeat)
            for name, method in METHODS.items():
                result = method(image, case["pitch_nm"] / 1000)
                row[name].append(result["angle_rad"])
        rows.append(row)
    groups = dict(all=rows, nominal=[r for r in rows if not r["differential_shift_nm"]],
                  shifted=[r for r in rows if r["differential_shift_nm"]])
    summary = {group: {name: counts(cases, name) for name in METHODS}
               for group, cases in groups.items()}
    return dict(seed=SEED, height_nm=600, relative_angle_tolerance=TOLERANCE,
                relative_repeat_limit=REPEAT_LIMIT,
                interpretation="Two noise draws per row. Null means abstention. Stable wrong "
                "pairs have two out-of-tolerance answers within 2% of their mean. The "
                "synthetic offsets are hypothetical, without measured detector calibration.",
                summary=summary, paired_cases=rows)


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
