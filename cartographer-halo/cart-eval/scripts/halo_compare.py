"""The fairness check, done cheaply on repos Qwen already FAILED in Stage C (thinking off, temperature 0).

Question: does ONE line of instruction make plain Qwen (thinking off) fix what it failed, about as well as
thinking on? If yes, training thinking-off proves little and we switch target before buying practice data.

Items: the first 2 Stage-C failures in each of the 8 exam kinds = 16 repos (seeds 2000+, never exam repos).
Same repos, same harness as Stage C (150 calls, 8 per reply); only the arm changes:
  off      thinking off, maker's recommended settings              (settings/qwen-think-off.json)
  off+line same + LINE appended to the task message                (settings/qwen-think-off.json)
  on       thinking on, maker's recommended settings               (settings/qwen-think-on.json)
Every attempt is saved in full (results/traces/compare/); passing thinking-on attempts are usable practice data.

Decision rule, fixed BEFORE any result (16 paired repos; B = off+line passes, A = off passes):
  B - A >= 5   the line closes much of the gap  -> switch target (make thinking-on cheaper), no data run as planned
  B - A <= 2   the line barely matters          -> proceed with thinking-off training as planned
  3 or 4       it helps somewhat                -> put the line in EVERY arm's prompt (strongest fair baseline),
                                                   then proceed as planned
No further check follows from any outcome. Caveat, same for both arms: these repos failed at temperature 0,
so some will pass now simply because the settings are right.

  python scripts/halo_compare.py --arm off --cap 4     # runs off and off+line (needs a qwen-think-off pre-flight)
  python scripts/halo_compare.py --arm on  --cap 7     # runs on                (needs a qwen-think-on pre-flight)
  python scripts/halo_compare.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402

hm.DB = "results/halo-compare.sqlite"
LINE = ("\n\nWork efficiently: once you have found the code that causes the failure, fix it with an edit right away, "
        "then run the tests to check your fix.")
PER_KIND = 2
SHEETS = {"off": "settings/qwen-think-off.json", "on": "settings/qwen-think-on.json"}


def items():
    """(kind, trial_seed) for the first PER_KIND Stage-C failures per exam kind, from the frozen mapping DB."""
    c = sqlite3.connect("results/halo-map.sqlite")
    out = []
    for kind in hm.EXAM_CELLS:
        seeds = [r[0] for r in c.execute("select trial_seed from experiments where run_id = ? and verdict = 'FAIL' "
                                         "order by trial_seed", (f"map-qwen-C/{kind}",))]
        out += [(kind, s) for s in seeds[:PER_KIND]]
    return out


def on_task(env, task, config):
    env.max_calls_per_turn = int(config.get("per_turn", 1))
    if config.get("line"):
        orig = env.opening_messages

        def opening():
            msgs = orig()
            msgs[1] = dict(msgs[1], content=msgs[1]["content"] + LINE)
            return msgs
        env.opening_messages = opening


hm.on_task = on_task


def jobs(arm: str, hz: dict):
    base = lambda kind: dict(hm.CELLS[kind], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"])  # noqa: E731
    out = []
    for kind, seed in items():
        if arm == "off":
            out.append((f"/off/{kind}", dict(base(kind), line=0), seed))
            out.append((f"/off+line/{kind}", dict(base(kind), line=1), seed))
        else:
            # 2026-12-04 verdict: the line goes into EVERY arm, this one included
            out.append((f"/on+line/{kind}", dict(base(kind), line=1), seed))
    return out


def report():
    c = sqlite3.connect(hm.DB)
    res = {}
    for run_id, verdict, seed, cost in c.execute("select run_id, verdict, trial_seed, cost_usd from experiments "
                                                 "where run_id like 'map-qwen-cmp-%'"):
        _, arm, kind = run_id.split("/", 2)
        res.setdefault(arm, {})[(kind, seed)] = (verdict, cost)
    for arm, d in res.items():
        p = sum(v == "PASS" for v, _ in d.values())
        e = sum(v == "ERROR" for v, _ in d.values())
        print(f"{arm:9s} pass {p}/{len(d)}  errors {e}  list ${sum(c for _, c in d.values()):.2f}")
    if "off" in res and "off+line" in res:
        both = set(res["off"]) & set(res["off+line"])
        a = sum(res["off"][k][0] == "PASS" for k in both)
        b = sum(res["off+line"][k][0] == "PASS" for k in both)
        d = b - a
        verdict = ("SWITCH target: the line closes much of the gap" if d >= 5 else
                   "PROCEED as planned: the line barely matters" if d <= 2 else
                   "PROCEED, with the line in every arm's prompt")
        print(f"paired repos {len(both)}: off {a}, off+line {b}, difference {d} -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["off", "on"])
    ap.add_argument("--cap", type=float, default=4.0, help="list-price USD cap for this arm")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print the jobs, spend nothing")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.arm:
        sheet = hs.apply(SHEETS[a.arm], trace_dir=os.path.join(hs.ROOT, "results", "traces", "compare"))
        js = jobs(a.arm, sheet["harness"])
        if a.dry:
            for j in js:
                print(j[0], j[2])
            print(len(js), "attempts")
            return
        hm.run_jobs(f"cmp-{a.arm}", js, a.parallel, a.cap)
    if a.report or a.arm:
        report()


if __name__ == "__main__":
    main()
