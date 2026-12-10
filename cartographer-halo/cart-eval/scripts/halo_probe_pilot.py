"""Probe-tool pilot: does an UNTRAINED thinking-off Qwen close the gap when given the probe tool?

Same 16 repos as the 2026-12-04 comparison (first 2 Stage-C failures per exam kind). ONE new arm:
  off+probe+line   thinking off, maker's settings, LINE nudge, probe tool   (settings/qwen-think-off-probe.json)
Known anchors on the same repos: off 1/16, off+line 5/16, on+line 14/16.

Decision rule, fixed BEFORE the run (P = off+probe+line passes of 16):
  P <= 8    the tool alone does not close the gap -> keep the probe for the entry and TRAIN the model to use it
            (lessons rewrite the thinking-on hand-arithmetic as probe calls); plain-SFT track continues in parallel
  P >= 12   the tool alone closes the gap -> training can add little on this eval; drop the probe from the
            entry's eval design and continue the plain thinking-off SFT plan
  9..11     gray zone -> keep the probe in the eval, train for it, but the writeup must report the tool-only
            baseline honestly either way
No further check follows from any outcome. The tool-only score is reported in the writeup whatever happens.

  python scripts/halo_probe_pilot.py --run --cap 5
  python scripts/halo_probe_pilot.py --report
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_compare as hc  # noqa: E402  (brings items(), LINE, and installs on_task into halo_map)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402

hm.DB = "results/halo-probe.sqlite"
SHEET = "settings/qwen-think-off-probe.json"
ANCHORS = {"off": 1, "off+line": 5, "on+line": 14}


def jobs(hz: dict):
    out = []
    for kind, seed in hc.items():
        cfg = dict(hm.CELLS[kind], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"], line=1)
        out.append((f"/off+probe+line/{kind}", cfg, seed))
    return out


def report():
    c = sqlite3.connect(hm.DB)
    rows = list(c.execute("select run_id, verdict, trial_seed, cost_usd from experiments "
                          "where run_id like 'map-qwen-probe/%'"))
    if not rows:
        print("no results yet")
        return
    passes = sum(v == "PASS" for _, v, _, _ in rows)
    errors = sum(v == "ERROR" for _, v, _, _ in rows)
    spend = sum(r[3] for r in rows)
    print(f"off+probe+line: pass {passes}/{len(rows)}  errors {errors}  list ${spend:.2f}")
    print("anchors on the same repos: " + "  ".join(f"{k} {v}/16" for k, v in ANCHORS.items()))
    if len(rows) - errors >= 14:  # only call the rule once (almost) all 16 are graded
        verdict = ("TOOL ALONE CLOSES THE GAP: drop the probe from the entry's eval; plain SFT plan continues"
                   if passes >= 12 else
                   "TOOL NEEDS TRAINING: keep the probe, write probe-call lessons" if passes <= 8 else
                   "GRAY ZONE: keep the probe and train for it; report the tool-only baseline honestly")
        print(f"pre-registered rule: P={passes} -> {verdict}")
    for run_id, v, seed, cost in sorted(rows):
        print(f"  {run_id.split('/', 1)[1]:28s} {seed:>12}  {v:5s} ${cost:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cap", type=float, default=5.0, help="list-price USD cap for the whole pilot")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.run or a.dry:
        sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, "results", "traces", "probe"))
        os.makedirs(os.path.join(hs.ROOT, "results", "traces", "probe"), exist_ok=True)
        js = jobs(sheet["harness"])
        if a.dry:
            for j in js:
                print(j[0], j[2])
            print(len(js), "attempts; probe gate:", os.environ.get("HALO_PROBE_TOOL"))
            return
        hm.run_jobs("probe", js, a.parallel, a.cap)
    if a.report or a.run:
        report()


if __name__ == "__main__":
    main()
