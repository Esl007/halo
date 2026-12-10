"""Fresh-repo check: a trained student (thinking OFF, nudge line, no trace tool) on 104 NEVER-SEEN repos of the 8
exam kinds (13 each), seeds 150000+: outside datagen (100100-101613), gate (120000-120002), self-imitation sampling
(140100-141410, partly sft2's own lessons), old stages (2000+) and the sealed exam (900000+). A tighter estimate
of real skill than the 24-repo gate. Graded live by the hardened grader.

  python3 -I scripts/halo_fresh.py --dry
  python3 -I scripts/halo_fresh.py --run --url <base>/v1 --key-file <f> --tag sft2 --parallel 12
  python3 -I scripts/halo_fresh.py --report --tag sft2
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
import halo_datagen as hd  # noqa: E402
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402
import halo_trace_datagen as td  # noqa: E402

hm.DB = "results/halo-fresh.sqlite"
hm.on_task = hd.on_task
SHEET = "settings/qwen-think-off-modal.json"
SEED0 = 150000
PER_KIND = 13


def jobs(hz):
    out = []
    for i in range(PER_KIND):
        for j, k in enumerate(hm.EXAM_CELLS):
            out.append((f"/fresh/{k}", dict(hm.CELLS[k], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"],
                                            line=1), SEED0 + i * 100 + j))
    return out


def report(tag):
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict from experiments where run_id like ?", (f"map-qwen-fresh-{tag}/%",)))
    c.close()
    per = {}
    for run_id, v in rows:
        per.setdefault(run_id.split("/")[-1], Counter())[v] += 1
    for k in hm.EXAM_CELLS:
        d = per.get(k, Counter())
        print(f"{k:12s} PASS {d['PASS']:2d} / {sum(d.values()):2d}")
    tot = sum(per.values(), Counter())
    n = len(rows)
    print(f"TOTAL {tag}: PASS {tot['PASS']} / {n} = {tot['PASS'] / max(n, 1):.0%} (FAIL {tot['FAIL']}, ERROR {tot['ERROR']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--key-file")
    ap.add_argument("--tag", default="sft2")
    ap.add_argument("--parallel", type=int, default=12)
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.report:
        report(a.tag)
        return
    trace_dir = os.path.join(hs.ROOT, "results", "traces", f"fresh-{a.tag}")
    sheet = hs.apply(SHEET, trace_dir=trace_dir)
    assert not os.environ.get("HALO_TRACE_TOOL"), "no trace tool on this track"
    js = jobs(sheet["harness"])
    assert all(150000 <= s < 152000 for _, _, s in js)
    if a.dry:
        print(len(js), "jobs, seeds", min(j[2] for j in js), "..", max(j[2] for j in js), dict(Counter(j[0] for j in js)))
        return
    assert a.url and a.url.rstrip("/").endswith("/v1")
    key = open(a.key_file).readline().strip()
    os.makedirs(trace_dir, exist_ok=True)
    run = f"map-qwen-fresh-{a.tag}"
    td.endpoint_check("fresh", a.url.rstrip("/"), sheet, key)
    td.run(run, td.skip_done(js, run), a.url.rstrip("/"), key, sheet["harness"], 500.0, a.parallel)


if __name__ == "__main__":
    main()
