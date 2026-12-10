"""Round 3 targeted practice: sft2 (thinking OFF, nudge line, no trace tool) attempts FRESH repos weighted at its
weak spot. Graded live by the hardened grader; the exporter keeps clean wins (max 2 per repo) as lessons for sft3.

Study mix: see PLAN (failure-map weighted, user-approved 2026-12-07).
  two-bug repos   100 repos x 4 tries   (80 two_bugs + 20 v_twobugs8)  - sft2: two_bugs 5/13 fresh, 6/15 hard
  medium kinds     30 repos x 1 try     (dist3, lookalike, mod12, distractors)
  strong kinds     14 repos x 1 try     (base, mod8, clone) - keeps them from fading
Seeds 160000+: outside datagen (100100-101613), gate (120000-2), round-2 sampling (140100-141410), the fresh-104
MEASUREMENT set (150000-151207, incl. the 13 two-bug repos sft3 will be re-measured on) and the exam (900000+).
Tries are separate run suffixes (/t0../t3) so resume and the exporter treat them as distinct episodes.

  python3 -I scripts/halo_round3.py --dry
  python3 -I scripts/halo_round3.py --run --url <base>/v1 --key-file <f> --parallel 24
  python3 -I scripts/halo_round3.py --report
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

hm.DB = "results/halo-round3.sqlite"
hm.on_task = hd.on_task
SHEET = "settings/qwen-think-off-modal.json"
TRACE_DIR = os.path.join("results", "traces", "round3")
RUN = "map-qwen-r3"
CFG = dict(hd.STRATA)
# Failure map (sft2 on gate + fresh-104 + hard tier, 157 graded): n_bugs=2 fails 65% vs 25% for one bug; repo size
# does NOT add difficulty; 31/54 failures are visible_fixed_hidden_broken or fudged_pass (stops before the REAL fix).
# User rule 2026-12-07: give failing types the significant share; every kind up to 4 tries, retries only for
# repos not yet solved (--try N >= 1 skips solved repos).
# Fable review (2026-12-07, user-approved "go with revision"): two-bug lessons are only 5/208 (2.4%) vs 12.5% of the
# exam, so heavy two-bug sampling fills a hole; but mod12 is the thinnest kind (12 lessons) -> 13 repos moved there.
PLAN = [("two_bugs", 60, 4), ("v_twobugs8", 12, 4),
        ("dist3", 14, 4), ("v_dist2", 6, 4), ("lookalike", 10, 4), ("v_lookclone", 6, 4),
        ("mod12", 16, 4), ("distractors", 12, 4), ("clone", 6, 4),
        ("base", 5, 4), ("mod8", 5, 4)]


def jobs(hz):
    out = []
    for j, (kind, n_repos, tries) in enumerate(PLAN):
        for i in range(n_repos):
            seed = 160000 + i * 100 + j
            for t in range(tries):
                out.append((f"/r3/{kind}/t{t}", dict(CFG[kind], tool_budget=hz["tool_budget"],
                                                      per_turn=hz["per_turn"], line=1), seed))
    # interleave so an early stop still covers every kind, and the 4 tries of a repo are spread out in time
    return sorted(out, key=lambda x: (x[0].rsplit("/t", 1)[1], x[2] % 100 * 0 + (x[2] - 160000) // 100, x[0]))


def solved_seeds():
    """(kind, seed) pairs that already have a PASS in our DB - user rule 2026-12-07: retries go ONLY to unsolved repos."""
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        return set()
    c = sqlite3.connect(db)
    out = {(r[0].split("/")[2], r[1]) for r in c.execute(
        "select run_id, trial_seed from experiments where verdict = 'PASS' and run_id like ?", (RUN + "/%",))}
    c.close()
    return out


def report():
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict, trial_seed from experiments where run_id like ?", (RUN + "/%",)))
    c.close()
    per, repo_wins = {}, {}
    for run_id, v, seed in rows:
        kind = run_id.split("/")[2]
        per.setdefault(kind, Counter())[v] += 1
        repo_wins.setdefault((kind, seed), []).append(v == "PASS")
    for k in sorted(per):
        d = per[k]
        n = sum(d.values())
        reps = [w for (kk, _), w in repo_wins.items() if kk == k]
        solved = sum(any(w) for w in reps)
        print(f"{k:12s} attempts {n:3d}  PASS {d['PASS']:3d} ({d['PASS'] / max(n, 1):.0%})  ERROR {d['ERROR']:2d}  "
              f"repos solved at least once {solved}/{len(reps)}")
    tot = sum(per.values(), Counter())
    print(f"TOTAL attempts {len(rows)}  PASS {tot['PASS']}  FAIL {tot['FAIL']}  ERROR {tot['ERROR']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--key-file")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--try", dest="try_n", type=int, help="run ONLY try N (0-3); tries >=1 skip repos already solved")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.report:
        report()
        return
    sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, TRACE_DIR))
    assert not os.environ.get("HALO_TRACE_TOOL"), "no trace tool on this track"
    js = jobs(sheet["harness"])
    seeds = {s for _, _, s in js}
    if a.try_n is not None:
        js = [j for j in js if j[0].endswith(f"/t{a.try_n}")]
        if a.try_n >= 1:
            done = solved_seeds()
            before = len(js)
            js = [j for j in js if (j[0].split("/")[2], j[2]) not in done]
            print(f"[round3] try {a.try_n}: {before - len(js)} repos already solved -> skipped; {len(js)} unsolved to retry",
                  flush=True)
    assert all(160000 <= s < 170000 for s in seeds), "seed block collision"
    if a.dry:
        kinds = Counter(sf.split("/")[2] for sf, _, _ in js)
        repos = Counter(sf.split("/")[2] for sf, _, s in {(sf.rsplit('/t', 1)[0], 0, s) for sf, _, s in js})
        print(f"{len(js)} attempts on {len(seeds)} repo seeds; attempts per kind {dict(kinds)}; repos per kind {dict(repos)}")
        print("first 6:", [(sf, s) for sf, _, s in js[:6]])
        return
    assert a.url and a.url.rstrip("/").endswith("/v1")
    key = open(a.key_file).readline().strip()
    os.makedirs(os.path.join(hs.ROOT, TRACE_DIR), exist_ok=True)
    td.endpoint_check("round3", a.url.rstrip("/"), sheet, key)
    td.run(RUN, td.skip_done(js, RUN), a.url.rstrip("/"), key, sheet["harness"], 1000.0, a.parallel)


if __name__ == "__main__":
    main()
