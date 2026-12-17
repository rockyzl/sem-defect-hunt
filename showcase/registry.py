"""Rebuild the standalone Chinese practice register from the sanitized JSON.
Run python -B showcase/registry.py from sem-defect-hunt. No network or private ZIPs.
"""
from html import escape
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "results" / "practice-registry.json"
OUTPUT = HERE.parents[1] / "SEM_Practice_Registry_v5.html"
TITLES = ("", "大颗粒定位", "大颗粒直径", "金电极裂纹", "M4 断路", "M3 短路",
          "缺失纳米柱", "未刻蚀薄膜", "电极间隙小颗粒", "纳米柱侧壁倾角")
BASE = (0, 51, 7, 4, 8, 5, 4, 4, 5, 10)
FOCUS = {4, 5, 8, 9}
BATCHES = {"SEM_Validation_Evidence.zip": "validation", "SEM_Followup_Evidence.zip": "followup",
           "SEM_Stability_Evidence.zip": "stability", "SEM_Accuracy_Evidence.zip": "accuracy",
           "SEM_Angle_Evidence.zip": "angle"}
FEEDBACK = {"correct": "通过", "not at the target": "位置偏离目标",
            "target not sharp": "目标不清晰", "target too small in the image": "目标太小",
            "value out of tolerance": "数值超出容差"}
STATUS = {"ok": "首答通过", "retry": "补答通过", "miss": "已答未过", "skip": "未提交"}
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
    label = f"{median(times):.1f} 秒" if times else "—"
    return f'<td class="plan">{ratio(samples)}<small>{label}</small></td>'


def batch_text(rows):
    if not rows:
        return "暂无记录"
    return f'首答 {ratio(rows)}，最终通过 {sum(r["solved"] for r in rows)}/{len(rows)}'


def review_text(rows):
    if not rows:
        return ""
    breakdown = []
    for q in (8, 9):
        sample = [r for r in rows if r["q"] == q]
        if not sample:
            continue
        modes = []
        for review, label in (("automatic", "程序独立判断"),
                              ("interactive angle selection", "交互选角"),
                              ("interactive recovery", "交互复核")):
            subset = [r for r in sample if r.get("review") == review]
            if subset:
                modes.append(f"{label} {ratio(subset)}")
        extra = f'（{"，".join(modes)}）' if modes else ""
        breakdown.append(f"Q{q} 首答 {ratio(sample)}{extra}。")
    return "".join(breakdown)


def stability_text(rows):
    return ("稳定性批　" + review_text(rows) + " 每题仅 5 个样品，错 1 个就会改变 20 个百分点。"
            "5 次都通过也不能证明下一次必过。") if rows else ""


def accuracy_text(rows):
    if not rows:
        return ""
    return ("准确率批　" + review_text(rows) +
            " 两道题样品数不同，优先逐题比较首答。交卷前补拍仍算同一次作答。")


def angle_text(rows, previous):
    if not rows:
        return ""
    prior = [r for r in previous if r["q"] == 9]
    before = f"准确率批 Q9 首答 {ratio(prior)}，" if prior else ""
    return (f"倾角批　{before}本批 Q9 首答 {ratio(rows)}。"
            f"本批 {len(rows)} 轮均经过交互选角，样品与上批不同。")


def rate(rows, key):
    passes = sum(r[key] for r in rows)
    pct = f"{100 * passes / len(rows):.1f}".removesuffix(".0")
    return f'<td><span class="rate"><b>{passes}</b><span>{pct}%</span></span></td>'


def recent(rows):
    blocks = []
    for r in rows[-3:]:
        k = state(r)
        title = f'第 {r["run"]} 轮 · {STATUS[k]}'
        blocks.append(f'<i class="{k}" title="{title}" aria-label="{title}">'
                      + {"ok": "首", "retry": "补", "miss": "错", "skip": "–"}[k] + '</i>')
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
    return "未计时" if s is None else f"{s:.2f} 秒"


def detail(row):
    q, n = row["q"], row["run"]
    status = state(row)
    batch = BATCHES.get(row["source"], "base")
    entries = []
    for i, a in enumerate(row["attempts"], 1):
        feedback = FEEDBACK[a["feedback"]]
        frame = "帧号未知" if a["frame"] is None else f'帧 {a["frame"]}'
        label = "passed" if a["ok"] else "failed"
        entries.append(f'<li class="{label}" title="{escape(a["feedback"])}"><span>{i} 答</span>'
                       f'<strong>{feedback}</strong><span>{frame}</span>'
                       f'<time>{seconds(a["s"])}</time></li>')
    if not entries:
        entries.append('<li class="empty">本轮没有提交记录</li>')
    note = f'<p>{escape(row["note"])}</p>' if row.get("note") else ""
    return (f'<article data-q="{q}" data-state="{status}" data-batch="{batch}">'
            f'<div class="run"><strong>Q{q} <span>· 第 {n} 轮</span></strong>'
            f'<small>{TITLES[q]}</small></div><div class="method">{escape(row["method"])}'
            f'<small>{row["frames"]} 帧 · {len(row["attempts"])} 次提交</small></div>'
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
    comparison = (f"同四题在验证批首答 {ratio(matched)}，复测批首答 {ratio(followup)}。"
                  f"复测批 3 秒内首答通过 {fast}/{len(followup)} 轮。"
                  if followup else "复测批尚无数据。")
    headers = ["题号", "题目", "轮次", "方法", "帧数", "提交次数", "结果", "首答通过", "最终通过"]
    for i in range(1, 4):
        headers.extend(f"第{i}答{x}" for x in ("反馈", "原文", "累计秒数", "帧号"))
    headers.extend(["备注", "来源"])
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
