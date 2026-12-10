"""Trace-tool pilot: does the trace tool RESCUE repos the teacher (thinking on) FAILED during datagen?

ONE arm on 18 items:
  on+trace+line   thinking on, maker's settings, LINE nudge, trace tool   (settings/qwen-think-on-trace.json)
Every attempt is saved in full (results/traces/trace-pilot/); passes double as teacher demonstrations.

Items (deterministic, from results/halo-datagen.sqlite, datagen rows only = run_id 'map-qwen-gen/%'):
  FAIL rows, kind = last segment of run_id. Iterate kinds in sorted order and take each kind's FAIL seeds
  sorted ascending, first 2 per kind, NO cap (18 items: two-bug repos are where the teacher fails most, so
  v_twobugs8 must stay in). Each item reuses its
  stratum's config (hm.CELLS, or the v_* cells copied from halo_datagen.py) with the sheet's tool limits and
  line=1, under run id /trace/<kind>.

Decision rule, fixed BEFORE the run (P = passes of 18; fires once >= 16 of 18 are graded):
  P >= 4                         the tool rescues real failures -> wire it into the GRPO env and add the wins
                                 as teacher demos
  P <= 1 AND trace called in     the tool is ignored -> rework before GRPO
    <25% of episodes
  otherwise                      gray zone -> report honestly, decide with the transcripts
Caveat: items were single FAIL samples at temperature 1.0, so some rescues would also happen on a plain
re-roll; the per-episode trace-call counts are the direct evidence of tool use.

  python scripts/halo_trace_pilot.py --dry
  python scripts/halo_trace_pilot.py --run --cap 6
  python scripts/halo_trace_pilot.py --report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_compare as hc  # noqa: E402,F401  (installs on_task with `line` support into halo_map)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402

hm.DB = "results/halo-trace.sqlite"  # halo_compare's import set its own DB; ours wins, set AFTER the imports
SHEET = "settings/qwen-think-on-trace.json"
SOURCE_DB = "results/halo-datagen.sqlite"
TRACE_DIR = os.path.join("results", "traces", "trace-pilot")
PER_KIND = 2

# Variety cells, copied verbatim from halo_datagen.py STRATA (the source of truth for these configs).
VARIETY = {
    "v_dist2": dict(hm.BASE, bug_distance=2, n_modules=8),
    "v_twobugs8": dict(hm.BASE, n_bugs=2, n_modules=8),
    "v_lookclone": dict(hm.BASE, lookalike_names=1, clone_trap=1),
    "v_hard1": dict(hm.BASE, n_modules=12, bug_distance=4),
    "v_hard2": dict(hm.BASE, n_modules=10, bug_distance=3, fanout=3),
}
VERDICT_NAMES = {"1": "PASS", "2": "FAIL", "3": "ERROR", "4": "REJECTED"}  # cartographer.store.schema.Verdict


def stratum_config(kind: str) -> dict:
    if kind in hm.CELLS:
        return dict(hm.CELLS[kind])
    return dict(VARIETY[kind])


def items() -> list[tuple[str, int]]:
    """(kind, trial_seed): the first PER_KIND datagen FAILs of every kind, no cap (rule in the docstring)."""
    c = sqlite3.connect(f"file:{os.path.join(hs.ROOT, SOURCE_DB)}?mode=ro", uri=True)
    fails: dict[str, list[int]] = {}
    # datagen rows only: the DB also holds a gate row (map-qwen-gate/...) that is not a datagen stratum
    for run_id, seed in c.execute("select run_id, trial_seed from experiments "
                                  "where verdict = 'FAIL' and run_id like 'map-qwen-gen/%'"):
        fails.setdefault(run_id.split("/")[-1], []).append(seed)
    c.close()
    for k in fails:
        fails[k] = sorted(set(fails[k]))
    return [(k, s) for k in sorted(fails) for s in fails[k][:PER_KIND]]


def jobs(hz: dict):
    out = []
    for kind, seed in items():
        cfg = dict(stratum_config(kind), tool_budget=hz["tool_budget"], per_turn=hz["per_turn"], line=1)
        out.append((f"/trace/{kind}", cfg, seed))
    return out


def n_trace_calls(rec: dict) -> int:
    n = 0
    for t in rec.get("turn_log") or []:
        for call in t.get("tool_calls") or []:
            name = call.get("name") or (call.get("function") or {}).get("name")
            n += name == "trace"
    return n


def report():
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):  # never let sqlite3.connect create a stray empty DB
        print("no results yet")
        return
    c = sqlite3.connect(db)
    try:
        rows = list(c.execute("select run_id, verdict, trial_seed, cost_usd from experiments "
                              "where run_id like 'map-qwen-trace/%'"))
    except sqlite3.Error:
        rows = []
    c.close()
    if not rows:
        print("no results yet")
        return
    passes = sum(v == "PASS" for _, v, _, _ in rows)
    fails = sum(v == "FAIL" for _, v, _, _ in rows)
    errors = sum(v == "ERROR" for _, v, _, _ in rows)
    spend = sum(r[3] or 0 for r in rows)
    print(f"on+trace+line: pass {passes}/{len(rows)}  fail {fails}  errors {errors}  list ${spend:.2f}")

    eps = []
    for f in sorted(glob.glob(os.path.join(hs.ROOT, TRACE_DIR, "*.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("run_id", "")).startswith("map-qwen-trace/"):
                continue
            v = VERDICT_NAMES.get(str(r.get("verdict")), str(r.get("verdict")))
            eps.append((r["run_id"].split("/")[-1], r.get("trial_seed"), v, r.get("cost_usd") or 0.0,
                        n_trace_calls(r)))
    print(f"per-episode ({len(eps)} trace records):")
    for kind, seed, v, cost, n in sorted(eps, key=lambda e: (e[0], e[1] or 0)):
        print(f"  {kind:12s} {seed:>8}  {v:5s} ${cost:.3f}  trace_calls={n}")
    frac = sum(e[4] >= 1 for e in eps) / len(eps) if eps else 0.0
    print(f"episodes with >= 1 trace call: {sum(e[4] >= 1 for e in eps)}/{len(eps)} = {frac:.0%}")
    print("caveat: items were single FAIL samples at temperature 1.0, so some rescues would also happen on a "
          "plain re-roll; the per-episode trace-call counts are the direct evidence of tool use.")
    if len(rows) - errors >= 16:  # only call the rule once (almost) all 18 are graded
        if passes >= 4:
            verdict = "TOOL RESCUES REAL FAILURES: wire it into GRPO; the wins become teacher demos"
        elif passes <= 1 and frac < 0.25:
            verdict = "TOOL IGNORED: rework before GRPO"
        else:
            verdict = "GRAY ZONE: report honestly, decide with the transcripts"
        print(f"pre-registered rule: P={passes}, trace use {frac:.0%} -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cap", type=float, default=6.0, help="list-price USD cap for the whole pilot")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print the jobs, spend nothing")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.run or a.dry:
        sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, TRACE_DIR))
        os.makedirs(os.path.join(hs.ROOT, TRACE_DIR), exist_ok=True)
        js = jobs(sheet["harness"])
        if a.dry:
            for j in js:
                print(j[0], j[2])
            print(len(js), "attempts; trace gate HALO_TRACE_TOOL =", os.environ.get("HALO_TRACE_TOOL"))
            return
        hm.run_jobs("trace", js, a.parallel, a.cap)
    if a.report or a.run:
        report()


if __name__ == "__main__":
    main()
