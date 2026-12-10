"""Hard tier: the trained student (thinking OFF, nudge line, no trace tool) on the 34 repos the TEACHER (thinking
ON, Nebius) FAILED during datagen. No lessons came from these repos (lessons are teacher PASSes only), so they are
clean for sft2. Any PASS = small think-off model solving a repo the big think-on model could not.
Graded live by the hardened grader.

  python3 -I scripts/halo_hardtier.py --dry
  python3 -I scripts/halo_hardtier.py --run --url <base>/v1 --key-file <f> --tag sft2 --parallel 12
  python3 -I scripts/halo_hardtier.py --report --tag sft2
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

hm.DB = "results/halo-hard.sqlite"
hm.on_task = hd.on_task
SHEET = "settings/qwen-think-off-modal.json"
CFG = dict(hd.STRATA)


def items():
    c = sqlite3.connect(f"file:{os.path.join(hs.ROOT, 'results/halo-datagen.sqlite')}?mode=ro", uri=True)
    rows = c.execute("select run_id, trial_seed from experiments where verdict='FAIL' and run_id like 'map-qwen-gen/%'")
    out = sorted({(r[0].split("/")[-1], r[1]) for r in rows})
    c.close()
    return out


def jobs(hz):
    return [(f"/hard/{k}", dict(CFG[k], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"], line=1), s)
            for k, s in items()]


def report(tag):
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict, trial_seed from experiments where run_id like ?",
                          (f"map-qwen-hard-{tag}/%",)))
    c.close()
    per = {}
    for run_id, v, _ in rows:
        per.setdefault(run_id.split("/")[-1], Counter())[v] += 1
    for k in sorted(per):
        print(f"{k:12s} PASS {per[k]['PASS']:2d}  FAIL {per[k]['FAIL']:2d}  ERROR {per[k]['ERROR']:2d}")
    tot = sum(per.values(), Counter())
    print(f"TOTAL {tag}: PASS {tot['PASS']} / {len(rows)} on repos the thinking-ON teacher FAILED "
          f"(FAIL {tot['FAIL']}, ERROR {tot['ERROR']})")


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
    trace_dir = os.path.join(hs.ROOT, "results", "traces", f"hard-{a.tag}")
    sheet = hs.apply(SHEET, trace_dir=trace_dir)
    assert not os.environ.get("HALO_TRACE_TOOL"), "no trace tool on this track"
    js = jobs(sheet["harness"])
    if a.dry:
        print(len(js), "jobs:", dict(Counter(j[0] for j in js)))
        return
    assert a.url and a.url.rstrip("/").endswith("/v1")
    key = open(a.key_file).readline().strip()
    os.makedirs(trace_dir, exist_ok=True)
    run = f"map-qwen-hard-{a.tag}"
    td.endpoint_check("hard", a.url.rstrip("/"), sheet, key)
    td.run(run, td.skip_done(js, run), a.url.rstrip("/"), key, sheet["harness"], 200.0, a.parallel)


if __name__ == "__main__":
    main()
