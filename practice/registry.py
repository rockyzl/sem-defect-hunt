"""Build a sanitized practice ledger from private evidence, without extracting ZIPs.

Run from sem-defect-hunt: python -B practice/registry.py ..
Add --validation ../SEM_Validation_Evidence.zip for the 24-run validation.
Also add --followup ../SEM_Followup_Evidence.zip for the 12-run follow-up.
Add --stability ../SEM_Stability_Evidence.zip for the next 10 samples.
Add --accuracy ../SEM_Accuracy_Evidence.zip for Q8 R17-20 and Q9 R22-29.
Finally add --angle ../SEM_Angle_Evidence.zip for Q9 R30-37.
Frames are zero-based within each run. The time s is cumulative client time
from activation to that verdict, not the server clock. No answer is [].
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from zipfile import ZipFile

RESULTS = Path(__file__).resolve().parents[1] / "results"
FEEDBACK = {"correct", "not at the target", "target not sharp",
            "target too small in the image", "value out of tolerance"}
VALIDATION = "SEM_Validation_Evidence.zip"
FOLLOWUP = "SEM_Followup_Evidence.zip"
FOLLOWUP_START = {4: 12, 5: 9, 8: 9, 9: 14}
STABILITY = "SEM_Stability_Evidence.zip"
STABILITY_START = {8: 12, 9: 17}
ACCURACY = "SEM_Accuracy_Evidence.zip"
ACCURACY_RANGES = {8: range(17, 21), 9: range(22, 30)}
ANGLE = "SEM_Angle_Evidence.zip"
STABILITY_METHODS = {"automatic": "程序独立定位与双倍率复核",
                     "interactive angle selection": "同柱双探测器与交互选角",
                     "interactive recovery": "程序暂停后交互复核"}
# Only trusted labels may enter the public summary, HTML and CSV.
STABILITY_NOTES = {
    "confirmed": "两档倍率下定位一致。",
    "paired": "对照同一根柱的两种探测器图像。",
    "edge_disagreement": "边缘定义有分歧，需复核柱顶与柱脚。",
    "signal_review": "弱信号需复核候选区域。",
    "reacquired": "首答前重新采图。",
    "uncertain": "证据不足，保留不确定性。",
    "recovered": "采用交互复核流程。",
}
METHODS = {2: "双视野筛选与低剂量径向测量", 3: "焊盘候选与裂纹弧长中点",
           4: "三视野 M4 断口与双倍率复核", 5: "M3 条带亮斑与双探测器接触检查",
           6: "刻蚀区四边与方块中心", 7: "薄膜四边与边长均值",
           8: "双梳区定位与两档 ETD 复核", 9: "同柱双探测器与交互选边"}


def _check(test, message):
    if not test:
        raise ValueError(message)


def _attempt(ok, feedback, seconds, frame):
    _check(type(ok) is bool and feedback in FEEDBACK and ok == (feedback == "correct"),
           "Unknown or inconsistent verdict")
    _check(seconds is None or (type(seconds) in (int, float) and
           math.isfinite(seconds) and seconds >= 0), "Invalid time")
    return dict(ok=ok, feedback=feedback, s=seconds, frame=frame)


def _row(q, run, method, frames, attempts, source, note=""):
    _check(type(q) is int and 1 <= q <= 9 and type(run) is int and run >= 1,
           "Invalid run index")
    _check(type(frames) is int and frames >= 0, "Invalid frame count")
    _check(len(attempts) <= 3 and not any(a["ok"] for a in attempts[:-1]),
           "Attempt after solve or third submission")
    for a in attempts:
        f = a["frame"]
        _check(f is None or (type(f) is int and 0 <= f < frames), "Invalid frame")
    return dict(q=q, run=run, method=method, frames=frames, attempts=attempts,
                first=bool(attempts and attempts[0]["ok"]),
                solved=bool(attempts and attempts[-1]["ok"]), source=source, note=note)


def _q1(root):
    # The 48-run archive repeats the first six. Use the original verdict log
    # for those six, as its third attempt in run 1 is not a separate field there.
    name = "SEM_Practice_01_2026-12-17.zip"
    with ZipFile(root / name) as z:
        report = json.loads(z.read("report.json"))
    for r in report["runs"]:
        n = r["run"]
        answers = [_attempt(a["correct"], a["feedback"], a["elapsed_s"],
                            r["frames"].index(a["frame"])) for a in r["attempts"]]
        method = "交互调试" if n == 1 else ("程序提名与交互复核" if n <= 3 else "单视野自动定位")
        yield _row(1, n, method, len(r["frames"]), answers, name,
                   "中途重连，累计耗时为近似值。" if n == 1 else "")

    name = "SEM_particle_48_evidence.zip"
    with ZipFile(root / name) as z:
        records = json.loads(z.read("records.json"))
    for n in range(7, 49):
        r = records[str(n)]
        count = len(r["source_files"])
        answers, note = [], ""
        if n <= 42:
            method = "单视野自动定位" if n <= 18 else (
                "双视野自动定位" if n <= 30 else "双视野定位与提交前复核")
            m = r["metrics"]
            _check(m["trial"] == n and m["frames"] == count, "Mismatched particle run")
            if m["submitted"]:
                answers.append(_attempt(m["correct"], m["outcome"], m["client_s"], count - 1))
            else:
                note = "候选不唯一或缺失，未提交。"
        else:
            method = "开局单帧盲答与程序补答"
            answers = [_attempt(r["first"], r["model_reason"], r["times_s"]["model"], 0),
                       _attempt(r["second"], "correct", r["times_s"]["program"], count - 1)]
        yield _row(1, n, method, count, answers, name, note)

    name = "field-evaluation.json"
    for r in json.loads((RESULTS / name).read_text(encoding="utf-8"))["live_model"]:
        _check(r["submissions"] == 1 and r["passed"], "Unexpected live model verdict")
        answer = _attempt(r["passed"], "correct", r["client_seconds"], r["frames"] - 1)
        yield _row(1, r["n"], "视觉模型逐帧操作", r["frames"], [answer], name)


def _batch(path, name, method, *, initial=False):
    with ZipFile(path) as z:
        if initial:
            # Q1 rounds 19 and 49 in this archive are examples already in _q1.
            runs = json.loads(z.read("practice-ledger.json"))["runs_q2_to_q9"]
        else:
            runs = json.loads(z.read("runs.json"))
        submissions = json.loads(z.read("submissions.json"))
    groups = defaultdict(list)
    for s in submissions:
        if not initial or s["q"] != 1:
            groups[s["q"], s["practice_run"]].append(s)
    for r in runs:
        q, n = r["q"], r["practice_run"]
        history = sorted(groups.pop((q, n), []), key=lambda s: s["attempt"])
        answers = []
        for i, s in enumerate(history, 1):
            _check(i == s["attempt"], "Missing or duplicate attempt")
            answers.append(_attempt(s["accepted"], s["feedback"], s.get("client_s"),
                                    s.get("frame")))
        if initial:
            count, expected = r["frames"], len(r["submissions"])
            solved = r["status"] == "solved"
        else:
            count, expected, solved = r["frame_count"], r["submissions"], r["solved"]
        label = method[q] if isinstance(method, dict) else method
        row = _row(q, n, label, count, answers, name)
        if name in (STABILITY, ACCURACY, ANGLE):
            review = r.get("review")
            _check(isinstance(review, str) and review in STABILITY_METHODS,
                   "Unknown stability review method")
            _check((review != "automatic" or q == 8) and
                   (review != "interactive angle selection" or q == 9),
                   "Stability method does not match question")
            code = r.get("stability_note")
            row["review"] = review
            row["method"] = STABILITY_METHODS[review]
            row["note"] = STABILITY_NOTES.get(code, "") if isinstance(code, str) else ""
        _check(len(answers) == expected and solved == row["solved"], "Inconsistent summary")
        if "first_accepted" in r and (answers or r["first_accepted"] is not None):
            _check(row["first"] == r["first_accepted"], "Inconsistent first verdict")
        yield row
    _check(not groups, "Submission without a matching run")


def _ordered(rows):
    ordered = sorted(rows, key=lambda r: (r["q"], r["run"]))
    seen = defaultdict(int)
    for r in ordered:
        seen[r["q"]] += 1
        _check(r["run"] == seen[r["q"]], "Duplicate or missing practice run")
    return ordered


def build(directory):
    """Return the fixed 98-run baseline, irrespective of later ZIPs."""
    root = Path(directory)
    rows = list(_q1(root))
    for name, method in [
        ("SEM_Practice_Evidence.zip", "初次探索与交互测量"),
        ("SEM_First_Try_Evidence.zip", "四题复测与交互复核"),
        ("SEM_Five_Task_Evidence.zip", "五题复测与数值测量"),
        ("SEM_Paired_Evidence.zip", {2: "双探测器径向测径", 9: "双探测器配对与交互选边"}),
    ]:
        rows.extend(_batch(root / name, name, method, initial=name == "SEM_Practice_Evidence.zip"))
    _check(len(rows) == 98, "Incomplete baseline")
    return _ordered(rows)


def append_validation(rows, path):
    """Return a new list including a batch in SEM_Paired_Evidence format."""
    new = list(_batch(Path(path), VALIDATION, METHODS))
    notes = {(8,6): "低倍图上只有一行两像素。程序没有找到候选，复查行残差，放大两次后确认。",
             (8,7): "梳齿区较窄，固定裁剪漏检。分左右区查看行残差，双倍率复核位置和间隙。",
             (9,11): "三根柱的两种探测器读数很接近，首答仍偏低。上调估计后第二答通过。",
             (9,12): "双峰不清楚，按外沿和整段亮带宽度综合判断。",
             (9,13): "外缘有歧义，改焦后在两根柱上各复拍一对图，再判断倾角。"}
    for row in new:
        key=(row["q"],row["run"])
        row["note"] = notes.get(key, "")
        if key in {(8,6),(8,7)}:
            row["method"]="交互筛查两像素信号与双倍率复拍"
    return _ordered([*rows, *new])


def append_followup(rows, path):
    """Append only the authorized four sets of three, preserving previous verdicts."""
    new = list(_batch(Path(path), FOLLOWUP, METHODS))
    expected = {(q, run) for q, start in FOLLOWUP_START.items()
                for run in range(start, start + 3)}
    _check(len(new) == len(expected) and {(r["q"], r["run"]) for r in new} == expected,
           "Expected three new follow-up specimens each for Q4, Q5, Q8 and Q9")
    notes = {(8,11): "总览竖条高约 190 px，原筛选上限 180 px。提交前调整筛选，双倍率复核中心相差 0.006 µm。该轮属于开发样品。",
             (9,14): "ETD 接触边缘证据不足。复核 InLens 三柱和径向梯度后选值。",
             (9,15): "两通道落沿与接触边界分开评估，复核外侧边缘后选值。",
             (9,16): "两通道均有双峰。警惕共用同一条偏内的边，复核接触宽度后选值。"}
    for row in new:
        key=(row["q"], row["run"])
        if row["q"]==5:
            row["note"]="程序拟合颗粒边缘，目检复核 M3 层和相邻导线两侧接触。"
        if key in notes:
            row["note"]=notes[key]
        if key==(8,11):
            row["method"]="现场调整竖条筛选后双倍率复核"
    return _ordered([*rows, *new])


def append_stability(rows, path):
    """Require all ten distinct specimens in the predeclared ranges."""
    new = list(_batch(Path(path), STABILITY, ""))
    expected = {(q, n) for q, start in STABILITY_START.items() for n in range(start, start + 5)}
    _check(len(new) == len(expected) and {(r["q"], r["run"]) for r in new} == expected,
           "Expected five stability specimens each for Q8 and Q9")
    return _ordered([*rows, *new])


def append_accuracy(rows, path):
    """Append four Q8 and eight Q9 specimens without reusing previous runs."""
    new = list(_batch(Path(path), ACCURACY, ""))
    expected = {(q, n) for q, runs in ACCURACY_RANGES.items() for n in runs}
    _check(len(new) == len(expected) and {(r["q"], r["run"]) for r in new} == expected,
           "Expected accuracy specimens Q8 R17-20 and Q9 R22-29")
    _check(len(rows) == 144, "Accuracy requires the 144-run history")
    return _ordered([*rows, *new])


def append_angle(rows, path):
    """Require eight separately reviewed Q9 angle trials after the accuracy batch."""
    _check(len(rows) == 156, "Angle requires the 156-run history")
    new = list(_batch(Path(path), ANGLE, ""))
    _check(sorted((r["q"], r["run"]) for r in new) == [(9, n) for n in range(30, 38)],
           "Expected angle specimens Q9 R30-37")
    _check(all(r["review"] == "interactive angle selection" for r in new),
           "Expected interactive angle selection for Q9")
    return _ordered([*rows, *new])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--stability", type=Path)
    parser.add_argument("--accuracy", type=Path)
    parser.add_argument("--angle", type=Path)
    args = parser.parse_args()
    if args.angle and not args.accuracy:
        parser.error("--angle requires --accuracy, --stability, --followup and --validation")
    if args.accuracy and not args.stability:
        parser.error("--accuracy requires --stability, --followup and --validation")
    if args.stability and not args.followup:
        parser.error("--stability requires --followup and --validation")
    if args.followup and not args.validation:
        parser.error("--followup requires --validation")
    data = build(args.directory)
    if args.validation:
        data = append_validation(data, args.validation)
    if args.followup:
        data = append_followup(data, args.followup)
    if args.stability:
        data = append_stability(data, args.stability)
    if args.accuracy:
        data = append_accuracy(data, args.accuracy)
    if args.angle:
        data = append_angle(data, args.angle)
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
