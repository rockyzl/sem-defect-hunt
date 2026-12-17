"""Offline Q9 advisory. Run from the repository root with
python -B practice/validation/angle_guard.py > results/angle-guard.json

Subjective, retrospective diagnostic prompted by a shared-bias failure.
Repeated discrepancies indicate sensitivity to edge choice. Their sign
cannot identify the true edge or justify an answer correction.
"""
import json
from math import isfinite
from pathlib import Path
from time import perf_counter


MIN_SITES = 2
MIN_GAP = 0.10  # Relative width disagreement, not an angular error estimate.


def width_gap(frame):
    marks = frame.get("marks", {})
    ridge = marks.get("ridges", {}).get("width_nm")
    contact = marks.get("contact", {}).get("width_nm")
    if not all(isinstance(x, (float, int)) and not isinstance(x, bool)
               and isfinite(x) and x > 0 for x in (ridge, contact)):
        return None
    return (contact - ridge) / ridge


def advise(report):
    """Consume only read9 image diagnostics. Never infer an angle or submit."""
    # Match read9's last-frame-per-detector behavior after a refocus.
    latest = {(f["site"], f["detector"]): f for f in report["frames"]}
    paired = (set(report["paired_sites"])
              & set(report["summary"]["ridges"]["paired_sites"])
              & set(report["summary"]["contact"]["paired_sites"]))
    wider = narrower = compared = 0
    for site in paired:
        gaps = [width_gap(latest.get((site, d), {})) for d in ("inlens", "etd")]
        if None in gaps:
            continue
        compared += 1
        if min(gaps) >= MIN_GAP:
            wider += 1
        if max(gaps) <= -MIN_GAP:
            narrower += 1

    reasons = list(report["reasons"])
    if report["sensitivity"] is None:
        reasons.append("no edge sensitivity estimate")
    shared = max(wider, narrower) >= MIN_SITES
    if shared:
        direction = "wider" if wider >= narrower else "narrower"
        reasons.append(f"contact width at least {MIN_GAP:.0%} {direction} than ridge width "
                       f"on both detectors at {max(wider, narrower)} sites")
    return dict(advisory=bool(reasons), read9_hold=bool(report["reasons"]),
                shared_bias_risk=shared, comparison_available=compared >= MIN_SITES,
                compared_sites=compared, reasons=reasons)


def replay(inspect, runs):
    rows = []
    for run in runs:
        start = perf_counter()
        flags = advise(inspect(run))
        rows.append(dict(run=run, **flags, elapsed_s=round(perf_counter() - start, 4)))
    return {
        "scope": "Q9 offline replay. Elapsed seconds include image analysis and advisory only.",
        "limitations": ("Subjective retrospective heuristic, no proven performance. "
                        "An unflagged run may lack comparable sites or still have shared bias. "
                        "No submission decisions."),
        "rule": {"min_paired_sites": MIN_SITES, "min_relative_width_gap": MIN_GAP,
                 "reference": "ridge width", "same_direction_across_sites_and_detectors": True},
        "runs": rows,
    }


if __name__ == "__main__":
    if __package__:
        from . import read9
    else:
        import read9

    read9.ROOT = Path(__file__).resolve().parents[2] / "local/series/all"
    print(json.dumps(replay(read9.inspect, range(8, 17)), indent=2, allow_nan=False))
