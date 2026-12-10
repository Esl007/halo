"""Self-imitation sampling: the trained student (sft1, thinking OFF + nudge line) attempts FRESH training repos on
our own Modal server; the hardened grader (verify.py ground_truth_gap) grades every episode live, and the
exporter later keeps only clean, genuine wins as extra lessons for the next adapter (sft2).

No trace tool here: this feeds the no-tool track, whose judged eval exposes no trace tool.

Repos: datagen's strata minus the two-bug cells (sft1 is 0/3 on two_bugs at the gate - failures run to the tool
budget and buy almost no wins), on a fresh seed block 140100+ never used by datagen (100100-101613), the gate
(120000-120002), old stages (2000+) or the exam (900000+). Seed-major order keeps strata balanced if stopped early.

  python3 -I scripts/halo_selfimit.py --dry
  python3 -I scripts/halo_selfimit.py --test --url <base>/v1 --key-file <f>     # 1 repo per stratum, cap small
  python3 -I scripts/halo_selfimit.py --run  --url <base>/v1 --key-file <f> --parallel 16
  python3 -I scripts/halo_selfimit.py --report
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_datagen as hd  # noqa: E402  (STRATA; its on_task appends the nudge LINE)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402
import halo_trace_datagen as td  # noqa: E402  (run() + endpoint_check() + skip_done(), proven 2026-12-07)

hm.DB = "results/halo-selfimit.sqlite"  # set AFTER the imports (each imported runner sets its own)
hm.on_task = hd.on_task
SHEET = "settings/qwen-think-off-modal.json"
TRACE_DIR = os.path.join("results", "traces", "selfimit")
RUN = "map-qwen-selfimit"
RUN_TEST = "map-qwen-selfimit-test"
SEED0 = 140100
N_CYCLES = 14
DROP = {"two_bugs", "v_twobugs8"}
STRATA = [(n, c) for n, c in hd.STRATA if n not in DROP]
STRATA = list(dict(STRATA).items())  # datagen lists two_bugs twice; dedupe by name (none left after DROP anyway)


def jobs(hz):
    tb, pt = hz["tool_budget"], hz["per_turn"]
    out = []
    for i in range(N_CYCLES):
        for j, (name, cfg) in enumerate(STRATA):
            out.append((f"/si/{name}", dict(cfg, tool_budget=tb, per_turn=pt, line=1), SEED0 + i * 100 + j))
    return out


def test_jobs(hz):
    return [j for j in jobs(hz) if j[2] < SEED0 + 100]  # cycle 0 only: one repo per stratum


def report():
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict from experiments where run_id like ?", (RUN + "/%",)))
    n_test = c.execute("select count(*) from experiments where run_id like ?", (RUN_TEST + "/%",)).fetchone()[0]
    c.close()
    if n_test:
        print(f"(smoke slice: {n_test} rows under {RUN_TEST}/, not counted below)")
    per = {}
    for run_id, v in rows:
        per.setdefault(run_id.split("/")[-1], Counter())[v] += 1
    print(f"{'kind':12s} {'PASS':>5s} {'FAIL':>5s} {'ERROR':>5s}")
    for k in sorted(per):
        d = per[k]
        print(f"{k:12s} {d['PASS']:5d} {d['FAIL']:5d} {d['ERROR']:5d}")
    tot = sum(per.values(), Counter())
    print(f"{'TOTAL':12s} {tot['PASS']:5d} {tot['FAIL']:5d} {tot['ERROR']:5d}  of {len(rows)} graded rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--url", help="OpenAI base ending in /v1")
    ap.add_argument("--key-file")
    ap.add_argument("--cap", type=float, default=200.0, help="list-equivalent cap; real spend = GPU minutes")
    ap.add_argument("--parallel", type=int, default=16)
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.report:
        report()
        return
    sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, TRACE_DIR))
    hz = sheet["harness"]
    assert not os.environ.get("HALO_TRACE_TOOL"), "trace tool must be OFF for the no-tool track"
    js = test_jobs(hz) if a.test else jobs(hz)
    if a.dry:
        print(f"{len(js)} jobs over {N_CYCLES} cycles x {len(STRATA)} strata; seeds {js[0][2]}..{max(j[2] for j in js)}")
        print("strata:", [n for n, _ in STRATA])
        print("per-stratum:", dict(Counter(s for s, _, _ in js)))
        print("trace gate:", os.environ.get("HALO_TRACE_TOOL"), "| reasoning expected:", sheet["expect"]["reasoning"])
        return
    assert a.url and a.url.rstrip("/").endswith("/v1"), "--url must be the OpenAI base ending in /v1"
    key = open(a.key_file).readline().strip()
    os.makedirs(os.path.join(hs.ROOT, TRACE_DIR), exist_ok=True)
    run_name = RUN_TEST if a.test else RUN
    td.endpoint_check("selfimit", a.url.rstrip("/"), sheet, key)
    js = td.skip_done(js, run_name)
    td.run(run_name, js, a.url.rstrip("/"), key, hz, a.cap, a.parallel)


if __name__ == "__main__":
    main()
