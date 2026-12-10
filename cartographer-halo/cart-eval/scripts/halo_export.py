"""Lesson exporter: winning thinking-ON traces -> thinking-OFF SFT lessons (plain flavor).

Input:  trace JSONL files written by the evaluator's recorder (full messages + turn_log per episode).
Output: results/lessons/plain/lessons.jsonl          - one lesson per line: {"messages", "tools", "meta"}
        results/lessons/plain/lessons-noline.jsonl   - the same lessons with the nudge LINE stripped from the
                                                       prompt (insurance: reviewers noted every lesson bakes the
                                                       line in; the judged eval command must stay consistent)
        messages carry NO reasoning; tool-call arguments are PARSED DICTS (the Qwen chat template iterates
        them with |items and crashes on strings - found by rendering a lesson through the real template).
        The chat template (enable_thinking=false, assistant masks from the ORIGINAL template's
        {% generation %} tags) is the training script's job, not ours.

Filters, from the 2026-12-04/05 trace reviews (FINDINGS.md) and the two 2026-12-05 harness reviews:
  training seeds only                   - trial_seed in [100000, 900000); anchor repos (2000+) and the exam
                                          block (900000+) are REJECTED, so our before/after stays clean
  thinking-on sheet only                - lessons imitate the thinking-on policy, one distribution
  PASS verdict only                     - we imitate only graded successes
  clean episode                         - no truncated turns, no skipped calls, no tool errors
  tests pass after the last edit        - edit_file AND write_file both count as edits
  no consecutive identical tool call    - never teach the loop collapse that kills thinking-off
  no repeated call anywhere (>=3x)      - run_tests excepted; catches A,B,A,B loops the consecutive rule misses
  at most MAX_CALLS tool calls          - no meandering marathons as lessons
  multi-bug fudge rule                  - a two-bug repo whose final diff changes fewer than 2 source lines is
                                          a constant-fudge suspect (one slipped the verifier on 2026-12-05) and
                                          is rejected
  at most 2 lessons per task_seed       - presentation variants share programs; near-identical lessons capped
  structural round-trip                 - every tool_call answered, no user message after the prompt, no
                                          non-final assistant turn without tool calls (the truncation path
                                          fabricates those, and they teach the silent-stop failure)

  python -I scripts/halo_export.py                       # datagen traces (the default, and the only sane input)
  python -I scripts/halo_export.py <trace dir> ...
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Self-imitation export (student's own think-off wins) sets both: HALO_EXPORT_SHEET=qwen-think-off-modal.json and
# HALO_EXPORT_OUT=<separate dir>, so the 135 teacher lessons in results/lessons/plain are never overwritten.
OUT_DIR = os.environ.get("HALO_EXPORT_OUT") or os.path.join(ROOT, "results", "lessons", "plain")
MAX_CALLS = 40
MAX_PER_TASK_SEED = 2
TRAIN_SEED_LO, TRAIN_SEED_HI = 100000, 900000
REQUIRED_SHEET = os.environ.get("HALO_EXPORT_SHEET") or "qwen-think-on.json"
KEEP_MSG_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}
LINE = ("\n\nWork efficiently: once you have found the code that causes the failure, fix it with an edit right "
        "away, then run the tests to check your fix.")  # must equal halo_compare.LINE; checked in main()


def episode_records(dirs):
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for line in open(f):
                line = line.strip()
                if line:
                    yield f, json.loads(line)


def detail_map(rec) -> dict:
    return dict(p.split("=", 1) for p in (rec.get("detail") or "").split(";") if "=" in p)


def calls_of(rec):
    out = []
    for t in rec.get("turn_log") or []:
        for c in t.get("tool_calls") or []:
            fn = c.get("function", {})
            try:
                args = json.dumps(json.loads(fn.get("arguments") or "{}"), sort_keys=True)
            except ValueError:
                args = None  # unparseable arguments (e.g. a cut-off turn): the lesson is rejected below
            out.append((fn.get("name", "?"), args))
    return out


def last_test_passed(rec):
    """True when the last run_tests result reports 0 failed and no edit_file/write_file follows it."""
    msgs = rec.get("messages") or []
    ids = {}
    for t in rec.get("turn_log") or []:
        for c in t.get("tool_calls") or []:
            ids[c.get("id")] = c.get("function", {}).get("name")
    last_test, last_edit, pos = None, -1, 0
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                name = ids.get(c.get("id")) or c.get("function", {}).get("name")
                if name in ("edit_file", "write_file"):
                    last_edit = i
        if m.get("role") == "tool" and ids.get(m.get("tool_call_id")) == "run_tests":
            last_test, pos = str(m.get("content") or ""), i
    if last_test is None or pos < last_edit:
        return False
    g = re.search(r"(\d+) failed, (\d+) passed", last_test)
    return bool(g and int(g.group(1)) == 0 and int(g.group(2)) > 0)


def ground_truth_check(rec):
    """None if the final diff is the REAL fix, else a reject reason. Rebuilds the task from the recorded
    config + seeds (offline, no API) and demands: the model's diff touches only files that actually differ
    from the reference, and every injected bug line is removed. Replaces the old >=2-changed-lines heuristic:
    the 2026-12-05 reviews proved the verifier passes compensating constant edits (7 fudges in 54 PASSes,
    verify.py returns PASS on matching outputs before any bug-site check), and this check, validated against
    all 54, flags exactly those 7."""
    import difflib
    from cartographer.codeworld.generate import GenerationFailed
    from cartographer.repo.compose import RepoParams, compose
    from cartographer.repo.evaluator import KNOWN_KEYS, params_from_config, task_seed
    cfg = rec.get("config") or {}
    p = params_from_config(RepoParams(), {k: v for k, v in cfg.items() if k in KNOWN_KEYS})
    s = task_seed(p, rec["trial_seed"])
    if s != rec.get("task_seed"):
        return f"task rebuild mismatch (rebuilt {s}, trace {rec.get('task_seed')})"
    try:
        t = compose(p, s)
    except GenerationFailed as e:
        return f"task rebuild failed: {e}"
    bugfiles = {pth for pth in t.files if t.files[pth] != t.reference_files.get(pth)}
    bug_lines = set()
    for pth in bugfiles:
        for ln in difflib.unified_diff(t.files[pth].splitlines(), t.reference_files[pth].splitlines(),
                                       lineterm="", n=0):
            if ln.startswith("-") and not ln.startswith("---"):
                bug_lines.add((pth, ln[1:].strip()))
    diff = rec.get("diff") or ""
    mfiles = {ln[6:] for ln in diff.splitlines() if ln.startswith("+++ ")}
    mrem = {ln[1:].strip() for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")}
    if not mfiles <= bugfiles:
        return f"fudge: edits {sorted(mfiles - bugfiles)} but the bugs are in {sorted(bugfiles)}"
    missed = [bl for bl in bug_lines if not (bl[0] in mfiles and bl[1] in mrem)]
    if missed:
        return f"fudge: {len(missed)}/{len(bug_lines)} injected bug line(s) not removed (e.g. {missed[0]})"
    return None


def writefile_probe(rec):
    """Reject reason if write_file touched a file that is NOT part of the final fix: the probe-by-rewriting
    pattern (flagged by both 2026-12-05 reviews; it teaches overwriting source files)."""
    fixed = {ln[6:] for ln in (rec.get("diff") or "").splitlines() if ln.startswith("+++ ")}
    for t in rec.get("turn_log") or []:
        for c in t.get("tool_calls") or []:
            fn = c.get("function", {})
            if fn.get("name") == "write_file":
                try:
                    path = json.loads(fn.get("arguments") or "{}").get("path")
                except ValueError:
                    path = None
                if path and path not in fixed:
                    return f"write_file probe on {path} (not part of the final fix)"
    return None


def structural_problems(msgs):
    probs = []
    if not msgs or msgs[0].get("role") != "system":
        probs.append("does not start with system")
    open_ids = set()
    for i, m in enumerate(msgs):
        r = m.get("role")
        if r not in ("system", "user", "assistant", "tool"):
            probs.append(f"msg {i}: bad role {r!r}")
        if r == "user" and i > 1:
            probs.append(f"msg {i}: user message after the prompt (truncation-continue residue)")
        if r == "assistant":
            if open_ids:
                probs.append(f"msg {i}: assistant while tool calls unanswered")
            open_ids = {c.get("id") for c in m.get("tool_calls") or []}
            if i < len(msgs) - 1 and not m.get("tool_calls"):
                probs.append(f"msg {i}: non-final assistant turn without tool calls (teaches silent stop)")
        elif r == "tool":
            tid = m.get("tool_call_id")
            if tid not in open_ids:
                probs.append(f"msg {i}: tool result for unknown call {tid!r}")
            open_ids.discard(tid)
    if open_ids:
        probs.append(f"ends with {len(open_ids)} unanswered tool call(s)")
    if msgs and msgs[-1].get("role") != "assistant":
        probs.append("does not end with an assistant message")
    elif msgs and (msgs[-1].get("tool_calls") or not str(msgs[-1].get("content") or "").strip()):
        probs.append("final assistant message is not a plain text summary")
    return probs


def clean_messages(rec):
    """Recorder messages -> lesson messages: reasoning stripped, arguments parsed, whitespace normalised,
    the final summary (recorded only in the turn log) appended. Returns (msgs, problem-or-None)."""
    msgs = []
    for m in rec.get("messages") or []:
        clean = {k: v for k, v in m.items() if k in KEEP_MSG_KEYS and v is not None}
        if clean.get("role") == "assistant":
            content = str(clean.get("content") or "")
            clean["content"] = content.strip() if content.strip() else ""
            fixed_calls = []
            for c in clean.get("tool_calls") or []:
                fn = dict(c.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args or "{}")
                    except ValueError:
                        return None, f"unparseable tool-call arguments in {fn.get('name')}"
                fixed_calls.append({**c, "function": fn})
            if fixed_calls:
                clean["tool_calls"] = fixed_calls
        msgs.append(clean)
    if msgs and msgs[-1].get("role") == "tool":
        last = (rec.get("turn_log") or [{}])[-1]
        text = (last.get("text") or "").strip()
        if text and not (last.get("tool_calls") or []):
            msgs.append({"role": "assistant", "content": text})
    return msgs, None


def to_lesson(rec, source_file):
    """(lesson, None) or (None, reject reason)."""
    seed = rec.get("trial_seed")
    if not isinstance(seed, int) or not (TRAIN_SEED_LO <= seed < TRAIN_SEED_HI):
        return None, f"trial_seed {seed} outside the training block [{TRAIN_SEED_LO}, {TRAIN_SEED_HI})"
    sheet = os.path.basename(str(rec.get("settings_sheet") or ""))
    if sheet != REQUIRED_SHEET:
        return None, f"settings sheet {sheet or '?'} is not {REQUIRED_SHEET}"
    if str(rec.get("verdict")) != "1":
        return None, "not a PASS"
    dm = detail_map(rec)
    for key in ("truncated_turns", "skipped_calls", "n_errors"):
        if int(dm.get(key, 0) or 0) > 0:
            return None, f"{key}={dm[key]} (not a clean episode)"
    calls = calls_of(rec)
    if any(a is None for _, a in calls):
        return None, "a tool call has unparseable arguments"
    if len(calls) > MAX_CALLS:
        return None, f"{len(calls)} calls > {MAX_CALLS}"
    for a, b in zip(calls, calls[1:]):
        if a == b:
            return None, f"consecutive identical call: {a[0]} {str(a[1])[:50]}"
    counts = {}
    for name, args in calls:
        if name != "run_tests":
            counts[(name, args)] = counts.get((name, args), 0) + 1
    worst = max(counts.values(), default=0)
    if worst >= 3:
        loop = next(k for k, v in counts.items() if v == worst)
        return None, f"repeated call {worst}x: {loop[0]} {str(loop[1])[:50]} (loop)"
    if not last_test_passed(rec):
        return None, "does not end with a passing test run after the last edit"
    why = writefile_probe(rec)
    if why:
        return None, why
    why = ground_truth_check(rec)
    if why:
        return None, why
    msgs, prob = clean_messages(rec)
    if prob:
        return None, prob
    probs = structural_problems(msgs)
    if probs:
        return None, "structure: " + "; ".join(probs[:3])
    lesson = {
        "messages": msgs,
        "tools": rec.get("tools") or [],
        "meta": {
            "run_id": rec.get("run_id"), "task_seed": rec.get("task_seed"), "trial_seed": seed,
            "kind": (rec.get("run_id") or "/?").rsplit("/", 1)[-1], "n_calls": len(calls),
            "source": os.path.basename(source_file), "settings_hash": rec.get("settings_hash"),
            "chars": sum(len(json.dumps(m)) for m in msgs),
        },
    }
    return lesson, None


def strip_line(lesson):
    out = json.loads(json.dumps(lesson))
    for m in out["messages"]:
        if m["role"] == "user" and LINE in (m.get("content") or ""):
            m["content"] = m["content"].replace(LINE, "")
    return out


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import halo_compare
    assert LINE == halo_compare.LINE, "LINE drifted from halo_compare.LINE - fix before exporting"
    dirs = sys.argv[1:] or [os.path.join(ROOT, "results", "traces", "datagen")]
    os.makedirs(OUT_DIR, exist_ok=True)
    kept, rejected, seen, per_task = [], [], set(), {}
    for f, rec in episode_records(dirs):
        rid = (rec.get("run_id"), rec.get("task_seed"), rec.get("trial_seed"))
        lesson, why = to_lesson(rec, f)
        if lesson and rid in seen:
            lesson, why = None, "duplicate episode (same run/task/trial)"
        if lesson and per_task.get(lesson["meta"]["task_seed"], 0) >= MAX_PER_TASK_SEED:
            lesson, why = None, f"task_seed already has {MAX_PER_TASK_SEED} lessons (shared-program cap)"
        if lesson:
            seen.add(rid)
            per_task[lesson["meta"]["task_seed"]] = per_task.get(lesson["meta"]["task_seed"], 0) + 1
            kept.append(lesson)
        else:
            rejected.append(((rec.get("run_id") or "?"), str(rec.get("task_seed"))[-5:], why))
    with open(os.path.join(OUT_DIR, "lessons.jsonl"), "w") as fh:
        for les in kept:
            fh.write(json.dumps(les) + "\n")
    with open(os.path.join(OUT_DIR, "lessons-noline.jsonl"), "w") as fh:
        for les in kept:
            fh.write(json.dumps(strip_line(les)) + "\n")

    by_kind = {}
    for les in kept:
        by_kind.setdefault(les["meta"]["kind"], []).append(les)
    total_chars = sum(l["meta"]["chars"] for l in kept)
    print(f"kept {len(kept)} lessons -> {OUT_DIR}/lessons.jsonl (+ lessons-noline.jsonl)")
    for k in sorted(by_kind):
        ls = by_kind[k]
        print(f"  {k:12s} {len(ls):3d} lessons  calls {min(l['meta']['n_calls'] for l in ls)}-"
              f"{max(l['meta']['n_calls'] for l in ls)}")
    print(f"total ~{total_chars:,} chars  (~{total_chars // 4:,} tokens at 4 chars/token)")
    print(f"\nrejected {len(rejected)}:")
    for rid, seedtail, why in rejected:
        print(f"  {rid:45s} {seedtail}  {why}")


if __name__ == "__main__":
    main()
