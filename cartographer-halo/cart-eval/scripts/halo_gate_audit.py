"""FREE audit of the gate results: replay the exporter's ground-truth check over every graded gate PASS.

The gate grader (verify.py) passes on matching outputs alone, so a compensating ("fudge") edit can score
PASS. Every episode's final diff is in the trace; Cartographer can rebuild the task's reference code from
the recorded config + seed offline. This script re-grades each PASS against ground truth: no GPU, no API,
no credits. FAILs are not audited (a fudge that still fails changes nothing).

Output: per-arm table [provably real / flagged] and a JSON dump of flagged cases for manual (Opus) review.

  python -I scripts/halo_gate_audit.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_export as hx  # noqa: E402  (ground_truth_check)

ROOT = os.path.dirname(HERE)
DB = os.path.join(ROOT, "results", "halo-gate.sqlite")
TRACES = os.path.join(ROOT, "results", "traces", "gate")
OUT = os.path.join(ROOT, "results", "gate-audit.json")


def graded_rows():
    c = sqlite3.connect(DB)
    return list(c.execute(
        "select run_id, trial_seed, verdict from experiments where run_id like 'map-qwen-gate1-%'"))


def trace_for(run_id, seed):
    """The graded trace record for (run_id, seed): the LAST record with that seed and cost_usd > 0
    (debug-run leftovers in the same file are the free api_error rows). In traces the pass/fail mark
    is `signature` ('pass'/'fail'), not `verdict` (which holds a numeric outcome code)."""
    arm, kind = run_id.split("/")[1], run_id.split("/")[2]
    path = os.path.join(TRACES, f"map-qwen-gate1-{arm}_{arm}_{kind}.jsonl")
    best = None
    with open(path) as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("trial_seed") == seed and (r.get("cost_usd") or 0) > 0:
                best = r
    return best


def main():
    rows = graded_rows()
    print(f"graded gate episodes in DB: {len(rows)}")
    audit = []
    counts = {}  # arm -> [real, flagged, fail, missing]
    for run_id, seed, verdict in sorted(rows):
        arm, kind = run_id.split("/")[1], run_id.split("/")[2]
        st = counts.setdefault(arm, {"real": 0, "flagged": 0, "fail": 0, "missing": 0})
        if verdict != "PASS":
            st["fail"] += 1
            continue
        rec = trace_for(run_id, seed)
        if rec is None:
            st["missing"] += 1
            audit.append({"arm": arm, "kind": kind, "seed": seed, "status": "TRACE MISSING"})
            continue
        assert rec["signature"] == "pass", f"{run_id} {seed}: DB says PASS, trace says {rec['signature']}"
        reason = hx.ground_truth_check(rec)
        if reason is None:
            st["real"] += 1
            audit.append({"arm": arm, "kind": kind, "seed": seed, "status": "real"})
        else:
            st["flagged"] += 1
            audit.append({"arm": arm, "kind": kind, "seed": seed, "status": "flagged", "reason": reason,
                          "diff": rec.get("diff"), "bug_module": rec.get("bug_module"),
                          "detail": rec.get("detail")})
    print(f"\n{'arm':6s} {'PASS(real)':>10s} {'flagged':>8s} {'FAIL':>6s} {'missing':>8s}")
    for arm in sorted(counts):
        s = counts[arm]
        print(f"{arm:6s} {s['real']:>10d} {s['flagged']:>8d} {s['fail']:>6d} {s['missing']:>8d}")
    with open(OUT, "w") as f:
        json.dump(audit, f, indent=1)
    print(f"\nper-episode verdicts -> {OUT}")
    for a in audit:
        if a["status"] != "real":
            print(f"  {a['arm']}/{a['kind']} seed {a['seed']}: {a['status']}: {a.get('reason', '')[:120]}")


if __name__ == "__main__":
    main()
