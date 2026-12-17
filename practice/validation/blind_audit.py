"""Offline audit of the first locked candidates, before human/agent review.

Run from the repository root with
python -B practice/validation/blind_audit.py ../SEM_Stability_Evidence.zip > results/blind-audit.json

Only the three small JSON tables are read. No candidate, submission or
inferred target values are emitted. Assumes a common positive target within
a run and inclusive 10% relative tolerance. Unrelated rejection reasons
supply no geometric constraint.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from zipfile import ZipFile


def require(condition):
    if not condition:
        raise ValueError("Inconsistent evidence tables")


def number(x):
    require(type(x) in (int, float) and x > 0)
    return Fraction(str(x))


def classify(candidate, attempts):
    """Exact partition into open intervals and their closed endpoints.

    Include candidate breakpoints and both unbounded-data tails. Sampling
    every cell is sufficient since no acceptance predicate changes inside it.
    """
    if candidate is None:
        return "abstained", "no_candidate"
    c = number(candidate)
    observations = [(number(a["answer_SI"]["value"]), a["accepted"])
                    for a in attempts
                    if a["accepted"] or a["feedback"] == "value out of tolerance"]
    bounds = sorted({10 * x / k for x in [c] + [v for v, _ in observations]
                     for k in (9, 11)})
    probes = bounds + [(a + b) / 2 for a, b in zip([0] + bounds, bounds)]
    probes.append(bounds[-1] * 2)

    def passes(x, target):
        return 9 * target <= 10 * x <= 11 * target

    possible = {passes(c, t) for t in probes if all(
        passes(x, t) == accepted for x, accepted in observations)}
    require(possible)
    if len(possible) > 1:
        return "ambiguous", "insufficient_feedback"
    return ("pass" if True in possible else "fail",
            "exact" if any(x == c for x, _ in observations) else "forced")


def key(row):
    return row["q"], row["practice_run"]


def audit(decisions, submissions, runs):
    calls = {key(d): d["helpers"] for d in decisions}
    by_run = defaultdict(list)
    for s in submissions:
        by_run[key(s)].append(s)
    require(len(calls) == len(decisions) == len(runs))
    require(set(calls) == set(by_run) == {key(r) for r in runs})
    rows = []
    panels = matches = 0
    for r in sorted(runs, key=key):
        q, run = key(r)
        require(q in (8, 9) and type(run) is int)
        attempts = sorted(by_run[q, run], key=lambda a: a["attempt"])
        require(1 <= len(attempts) == r["submissions"] <= 3)
        require([a["attempt"] for a in attempts] == list(range(1, len(attempts) + 1)))
        require(all(type(a["accepted"]) is bool for a in attempts))
        require(not any(a["accepted"] for a in attempts[:-1]))
        require(attempts[0]["accepted"] is r["first_accepted"]
                and attempts[-1]["accepted"] is r["solved"])
        require(0 <= r["panel_matches"] <= r["panel_comparisons"])
        panels += r["panel_comparisons"]
        matches += r["panel_matches"]
        outputs = [h["out"] for h in calls[q, run] if h["helper"] == f"locked{q}"]
        require(outputs)
        row = dict(q=q, practice_run=run, first_accepted=r["first_accepted"],
                   solved=r["solved"])
        if q == 8:
            hold = any("hold" in o for o in outputs)
            require(r["review"] == ("interactive recovery" if hold else "automatic"))
            row.update(hold=hold, recovered=hold and r["solved"])
        else:
            # Never select a later candidate, even when the first abstained.
            first = outputs[0]["candidate"]
            candidate = first["value"]
            unchanged = (None if candidate is None else
                         candidate == attempts[0]["answer_SI"]["value"])
            expected = r["program_before_review"]
            require(expected["predicted"] is (candidate is not None)
                    and expected["submitted_unchanged"] is unchanged
                    and expected["guard"] is first.get("guard", {}).get("advisory"))
            verdict, basis = classify(candidate, attempts)
            row.update(verdict=verdict, basis=basis, submitted_unchanged=unchanged,
                       advisory=expected["guard"])
        rows.append(row)

    q8 = [x for x in rows if x["q"] == 8]
    q9 = [x for x in rows if x["q"] == 9]
    counts = Counter(x["verdict"] for x in q9)
    return {
        "scope": ("Offline practice. Q9 uses the first recorded locked9 candidate and all "
                  "same-run scalar verdicts at inclusive 10% relative tolerance. "
                  "No exact target is available. Q8 recovery means solved after a hold. "
                  "Panel counts are aggregated from runs.json."),
        "panels": dict(matches=matches, comparisons=panels, mismatches=panels - matches),
        "q8": dict(runs=len(q8), holds=sum(x["hold"] for x in q8),
                   recovered=sum(x["recovered"] for x in q8),
                   hold_first_pass=sum(x["hold"] and x["first_accepted"] for x in q8),
                   automatic_first_pass=sum(not x["hold"] and x["first_accepted"] for x in q8)),
        "q9": dict(runs=len(q9), reviewed_first_pass=sum(x["first_accepted"] for x in q9),
                   unchanged=sum(x["submitted_unchanged"] is True for x in q9),
                   before_review={k: counts[k] for k in ("pass", "fail", "ambiguous", "abstained")}),
        "runs": rows,
    }


def read_archive(path):
    with ZipFile(path) as z:
        names = ("decision_log.json", "submissions.json", "runs.json")
        require(all(z.namelist().count(n) == 1 for n in names))
        return audit(*(json.loads(z.read(n)) for n in names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[3] / "SEM_Stability_Evidence.zip")
    result = read_archive(parser.parse_args().archive)
    require({key(r) for r in result["runs"]} ==
            {(q, start + i) for q, start in ((8, 12), (9, 17)) for i in range(5)})
    print(json.dumps(result, indent=2, allow_nan=False))
