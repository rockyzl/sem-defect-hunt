"""Rebuild the standalone English practice register from the sanitized JSON.
Run python -B showcase/registry.py from sem-defect-hunt. No network or private ZIPs.
"""
from html import escape
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "results" / "practice-registry.json"
OUTPUT = HERE.parents[1] / "SEM_Practice_Registry_v5.html"
TITLES = ("", "Particle center", "Particle diameter", "Pad crack", "M4 break", "M3 short",
          "Missing pillars", "Unetched film", "Comb gap particle", "Pillar taper")
BASE = (0, 51, 7, 4, 8, 5, 4, 4, 5, 10)
FOCUS = {4, 5, 8, 9}
BATCHES = {"SEM_Validation_Evidence.zip": "validation", "SEM_Followup_Evidence.zip": "followup",
           "SEM_Stability_Evidence.zip": "stability", "SEM_Accuracy_Evidence.zip": "accuracy",
           "SEM_Angle_Evidence.zip": "angle"}
FEEDBACK = {"correct": "Accepted", "not at the target": "Off target",
            "target not sharp": "Out of focus", "target too small in the image": "Target too small",
            "value out of tolerance": "Outside tolerance"}
STATUS = {"ok": "First try", "retry": "After retry", "miss": "Missed", "skip": "No answer"}
QUESTIONS = range(1, 10)


def state(row):
    if row["first"]:
        return "ok"
    if row["solved"]:
        return "retry"
    return "miss" if row["attempts"] else "skip"


def cohort(rows, name):
    return [r for r in rows if BATCHES.get(r["source"]) == name]


def first_times(rows):
    return [r["attempts"][0]["s"] for r in rows
            if r["attempts"] and r["attempts"][0]["s"] is not None]


def ratio(rows):
    return f'{sum(r["first"] for r in rows)}/{len(rows)}' if rows else "—"


def batch_cell(rows, name):
    samples = cohort(rows, name)
    times = first_times(samples)
    label = f"{median(times):.1f} s" if times else "—"
    return f'<td class="plan">{ratio(samples)}<small>{label}</small></td>'


def batch_text(rows):
    if not rows:
        return "No records"
    return f'First try {ratio(rows)}, solved {sum(r["solved"] for r in rows)}/{len(rows)}'


def review_text(rows):
    if not rows:
        return ""
    breakdown = []
    for q in (8, 9):
        sample = [r for r in rows if r["q"] == q]
        if not sample:
            continue
        modes = []
        for review, label in (("automatic", "automatic"),
                              ("interactive angle selection", "interactive angle selection"),
                              ("interactive recovery", "interactive review")):
            subset = [r for r in sample if r.get("review") == review]
            if subset:
                modes.append(f"{label} {ratio(subset)}")
        extra = f' ({", ".join(modes)})' if modes else ""
        breakdown.append(f"Q{q} first try {ratio(sample)}{extra}.")
    return " ".join(breakdown)


def stability_text(rows):
    return ("Stability. " + review_text(rows) + " With only five specimens per task, a single miss changes the rate by 20 percentage points."
            " Five passes cannot guarantee the next result.") if rows else ""


def accuracy_text(rows):
    if not rows:
        return ""
    return ("Accuracy. " + review_text(rows) +
            " The tasks have different sample counts. Compare first attempts by task. Extra scans before the first answer still count as one attempt.")


def angle_text(rows, previous):
    if not rows:
        return ""
    prior = [r for r in previous if r["q"] == 9]
    before = f"Accuracy batch Q9 first try {ratio(prior)}, " if prior else ""
    return (f"{before}angle batch Q9 first try {ratio(rows)}. "
            f"All {len(rows)} runs used interactive angle selection on different specimens from the previous batch.")


def rate(rows, key):
    passes = sum(r[key] for r in rows)
    pct = f"{100 * passes / len(rows):.1f}".removesuffix(".0")
    return f'<td><span class="rate"><b>{passes}</b><span>{pct}%</span></span></td>'


def recent(rows):
    blocks = []
    for r in rows[-3:]:
        k = state(r)
        title = f'Run {r["run"]} · {STATUS[k]}'
        blocks.append(f'<i class="{k}" title="{title}" aria-label="{title}">'
                      + {"ok": "1", "retry": "R", "miss": "×", "skip": "–"}[k] + '</i>')
    return '<td><div class="recent">' + ''.join(blocks) + '</div></td>'


def summary(groups):
    lines = []
    for q, rows in groups.items():
        lines.append(f'<tr data-q="{q}"><th scope="row"><a href="#q{q}">'
                     f'<small>Q{q}</small><span>{TITLES[q]}</span></a></th>'
                     f'<td>{len(rows)}</td>{rate(rows,"first")}{rate(rows,"solved")}'
                     f'{recent(rows)}' + ''.join(batch_cell(rows, name) for name in BATCHES.values())
                     + '</tr>')
    return ''.join(lines)


def seconds(s):
    return "Untimed" if s is None else f"{s:.2f} s"


def detail(row):
    q, n = row["q"], row["run"]
    status = state(row)
    batch = BATCHES.get(row["source"], "base")
    entries = []
    for i, a in enumerate(row["attempts"], 1):
        feedback = FEEDBACK[a["feedback"]]
        frame = "No frame ID" if a["frame"] is None else f'Frame {a["frame"]}'
        label = "passed" if a["ok"] else "failed"
        entries.append(f'<li class="{label}" title="{escape(a["feedback"])}"><span>Try {i}</span>'
                       f'<strong>{feedback}</strong><span>{frame}</span>'
                       f'<time>{seconds(a["s"])}</time></li>')
    if not entries:
        entries.append('<li class="empty">No answer recorded for this run</li>')
    note = f'<p>{escape(row["note"])}</p>' if row.get("note") else ""
    return (f'<article data-q="{q}" data-state="{status}" data-batch="{batch}">'
            f'<div class="run"><strong>Q{q} <span>· Run {n}</span></strong>'
            f'<small>{TITLES[q]}</small></div><div class="method">{escape(row["method"])}'
            f'<small>Frames {row["frames"]} · Answers {len(row["attempts"])}</small></div>'
            f'<b class="badge {status}">{STATUS[status]}</b><div class="verdicts">'
            f'<ol>{"".join(entries)}</ol>{note}</div></article>')


def csv_row(r):
    values = [f'Q{r["q"]}', TITLES[r["q"]], r["run"], r["method"], r["frames"],
              len(r["attempts"]), STATUS[state(r)], int(r["first"]), int(r["solved"])]
    for i in range(3):
        if i >= len(r["attempts"]):
            values.extend([""] * 4)
        else:
            a = r["attempts"][i]
            values.extend([FEEDBACK[a["feedback"]], a["feedback"], a["s"], a["frame"]])
    return values + [r.get("note", ""), r["source"]]


def render(rows):
    groups = {q: sorted((r for r in rows if r["q"] == q), key=lambda r: r["run"])
              for q in QUESTIONS}
    if len(rows) != sum(map(len, groups.values())):
        raise ValueError("Unknown exercise number")
    for q, group in groups.items():
        if len(group) < BASE[q] or [r["run"] for r in group] != list(range(1, len(group)+1)):
            raise ValueError(f"Missing or duplicate exercise in Q{q}")
    data = [r for g in groups.values() for r in reversed(g)]
    validation, followup = cohort(rows, "validation"), cohort(rows, "followup")
    stability = cohort(rows, "stability")
    accuracy = cohort(rows, "accuracy")
    angle = cohort(rows, "angle")
    matched = [r for r in validation if r["q"] in FOCUS]
    fast = sum(r["first"] and r["attempts"][0]["s"] is not None and r["attempts"][0]["s"] <= 3
               for r in followup)
    comparison = (f"On the same four tasks, first attempts passed on {ratio(matched)} validation runs and {ratio(followup)} repeat runs. "
                  f"Of the repeat runs, {fast}/{len(followup)} passed on the first try within 3 seconds."
                  if followup else "No repeat runs yet.")
    headers = ["Task ID", "Task", "Run", "Method", "Frames", "Answers", "Result", "First try", "Solved"]
    for i in range(1, 4):
        headers.extend(f"Attempt {i} {x}" for x in ("feedback", "raw verdict", "elapsed seconds", "frame"))
    headers.extend(["Notes", "Source"])
    payload = json.dumps([headers] + [csv_row(r) for r in data], ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    values = dict(
        VALIDATION=batch_text(validation), FOLLOWUP=batch_text(followup), COMPARISON=comparison,
        STABILITY=batch_text(stability), STABILITY_DETAIL=stability_text(stability),
        ACCURACY=batch_text(accuracy), ACCURACY_DETAIL=accuracy_text(accuracy),
        ANGLE=batch_text(angle), ANGLE_DETAIL=angle_text(angle, accuracy),
        LINES=summary(groups), TOTAL=len(rows), FIRST=rate(rows, "first"), FINAL=rate(rows, "solved"),
        BATCH_TOTALS=''.join(batch_cell(rows, name) for name in BATCHES.values()),
        SKIP=sum(not r["attempts"] for r in rows),
        ANSWERS=sum(len(r["attempts"]) for r in rows), FRAMES=sum(r["frames"] for r in rows),
        RETRY=sum(state(r) == "retry" for r in rows), MISS=sum(state(r) == "miss" for r in rows),
        DETAILS=''.join(map(detail, data)), CSV=payload,
        QUESTIONS=''.join(f'<option value="{q}">Q{q} · {TITLES[q]}</option>' for q in QUESTIONS),
    )
    template = (HERE / "registry.html").read_text(encoding="utf-8")
    for name, value in values.items():
        template = template.replace("@@" + name + "@@", str(value))
    return template


if __name__ == "__main__":
    OUTPUT.write_text(render(json.loads(INPUT.read_text(encoding="utf-8"))), encoding="utf-8")
    print(OUTPUT.name)
