"""Training-data generation for the Halo entry, Qwen/Qwen3.8-27B on Nebius with thinking ON.

Every paid episode is meant to be training data; base pass rates come out as a by-product. EVERYTHING is
kept: the evaluator's recorder writes the full episode (messages, per-turn reasoning, tool calls, verdict,
diff, latent knobs, cost) to results/traces/datagen/ for passes AND failures alike - failures are future
GRPO/DPO material, and the reasoning is the raw material for probe-flavor lessons. The exporter
(halo_export.py) is what filters; this script filters nothing.

Redesigned 2026-12-05 after the trace review (FINDINGS.md):
  - unhinted only (reviewers: hints teach blind edits; the H arm is gone)
  - the LINE nudge in every prompt (same text as the comparison and the future exam arms)
  - strata = the 8 exam kinds, two_bugs OVERSAMPLED x3 (zero lessons exist for it; both think-on failures
    were two_bugs "visible fixed, hidden broken"), plus variety cells with perturbed knobs so the model
    learns the skill, not the exam template
  - all limits from settings/qwen-think-on.json (tool budget 60, 8 calls/turn, $1.50 episode ceiling)
  - trial seeds 100000+; the exam owns 900000+ and the old stages used 2000+, so no overlap anywhere

Usage (from ~/halo-comp/cart-eval):
  python scripts/halo_datagen.py --dry             # print the job list, spend nothing
  python scripts/halo_datagen.py --test --cap 2    # smoke slice: one repo per exam kind, $2 list ceiling
  python scripts/halo_datagen.py --run --cap 55    # the full run (list-price cap, USD)
  python scripts/halo_datagen.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_compare as hc  # noqa: E402  (for LINE - one source of truth for the nudge text)
import halo_map as hm  # noqa: E402

hm.DB = "results/halo-datagen.sqlite"  # halo_compare's import set its own DB; ours wins, set AFTER the import

# Strata, revised after the 2026-12-05 reviews: exam kinds + ONE extra two_bugs (reviewers: two_bugs at x3 is
# the lowest-yield spend and its passes need a fudge check), plus variety cells including two HARD single-bug
# cells (the reviews found the old design taught mostly easy-repo behaviour the model already has).
STRATA: list[tuple[str, dict]] = (
    [(k, dict(hm.CELLS[k])) for k in hm.EXAM_CELLS]
    + [("two_bugs", dict(hm.CELLS["two_bugs"]))]
    + [
        ("v_dist2", dict(hm.BASE, bug_distance=2, n_modules=8)),
        ("v_twobugs8", dict(hm.BASE, n_bugs=2, n_modules=8)),
        ("v_lookclone", dict(hm.BASE, lookalike_names=1, clone_trap=1)),
        ("v_hard1", dict(hm.BASE, n_modules=12, bug_distance=4)),
        ("v_hard2", dict(hm.BASE, n_modules=10, bug_distance=3, fanout=3)),
    ]
)
# 100100: cycle seeds step by 100, stratum index j < 100 is added per job, and 100000-100009 are burnt
# (the paid test slice and the old gate run) - reviewers caught cycle 0 re-buying the test repos.
SEED0 = 100100
N_CYCLES = 16  # 16 cycles x 14 jobs = 224 attempts; a cycle is one trial-seed block through every stratum


def on_task(env, task, config):
    env.max_calls_per_turn = int(config.get("per_turn", 1))
    orig = env.opening_messages

    def opening():
        msgs = orig()
        msgs[1] = dict(msgs[1], content=msgs[1]["content"] + hc.LINE)
        return msgs
    env.opening_messages = opening


hm.on_task = on_task  # ours wins over halo_compare's, set AFTER the import


def jobs(n_cycles=N_CYCLES, hz=None):
    tb, pt = (hz or {}).get("tool_budget", 60), (hz or {}).get("per_turn", 8)
    out = []
    for i in range(n_cycles):
        for j, (name, cfg) in enumerate(STRATA):
            # EVERY stratum gets its own seed offset. Reviewers proved the old shared-seed scheme collapsed
            # base/lookalike/clone/distractors/v_lookclone onto ONE underlying program per cycle (those knobs
            # are presentation-only and do not enter the task seed): 224 jobs held only 160 distinct programs.
            seed = SEED0 + i * 100 + j
            out.append((f"/gen/{name}", dict(cfg, tool_budget=tb, per_turn=pt, line=1), seed))
    return out


def test_jobs(hz):
    """One repo per exam kind: verifies capture end-to-end on every kind, including two_bugs."""
    tb, pt = hz["tool_budget"], hz["per_turn"]
    return [(f"/gen/{k}", dict(hm.CELLS[k], tool_budget=tb, per_turn=pt, line=1), SEED0) for k in hm.EXAM_CELLS]


def skip_done(js):
    """Drop jobs that already have a graded (non-ERROR) row in the DB, so the run is resumable: a cap stop,
    a crash, or a staged launch never re-pays finished episodes (review fix, 2026-12-05)."""
    import sqlite3
    try:
        c = sqlite3.connect(hm.DB)
        # finished = graded, OR an ERROR that still cost money (a ceiling-hit episode): re-running those
        # would likely hit the $1.50 ceiling again (stage-1 executor's defect D1, 2026-12-05)
        done = {(r[0], r[1]) for r in c.execute(
            "select run_id, trial_seed from experiments where verdict != 'ERROR' or cost_usd > 0")}
    except sqlite3.Error:
        done = set()
    out = [j for j in js if (f"map-qwen-gen{j[0]}", j[2]) not in done]
    if len(out) < len(js):
        print(f"[gen] skipping {len(js) - len(out)} already-graded jobs; {len(out)} remain")
    return out


def report():
    s = hm.summarize("gen")
    os.makedirs("results/halo-datagen", exist_ok=True)
    json.dump(s, open("results/halo-datagen/report.json", "w"), indent=1)
    for cond, v in sorted(s.items()):
        print(cond, f"{v['passes']}/{v['n']}", v["pass_rate_ci95"], "errors", v["errors"], v["fail_modes"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--test", action="store_true", help="one repo per exam kind under a small cap")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    # 70: the reviews re-priced the run at $55-100 list (failures run to the $1.50 episode ceiling; the old
    # $42 figure extrapolated from easy first seeds). Seed-major ordering keeps strata balanced if it stops early.
    ap.add_argument("--cap", type=float, default=70.0)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args()
    import halo_settings
    os.chdir(halo_settings.ROOT)
    sheet = halo_settings.apply("settings/qwen-think-on.json",
                                trace_dir=os.path.join(halo_settings.ROOT, "results", "traces", "datagen"))
    os.makedirs(os.path.join(halo_settings.ROOT, "results", "traces", "datagen"), exist_ok=True)
    hz = sheet["harness"]
    if a.dry:
        js = jobs(hz=hz)
        for suffix, cfg, seed in js[:len(STRATA)]:
            print(suffix, seed, {k: v for k, v in cfg.items() if k not in ("tool_budget", "per_turn")})
        from collections import Counter
        print(f"... {len(js)} jobs total over {N_CYCLES} cycles; per-stratum:", dict(Counter(s for s, _, _ in js)))
        return
    if a.test:
        hm.run_jobs("gen", test_jobs(hz), a.parallel, min(a.cap, 2.0))
    elif a.run:
        js = skip_done(jobs(hz=hz))
        # v_twobugs8 dropped from the resume (both 2026-12-05 reviews): $1.54 bought 0 real lessons (its one
        # PASS was a constant fudge), ~12 jobs/$5 projected for ~1 lesson; two_bugs still covers multi-bug.
        # Filtered HERE, not in STRATA: removing a stratum would shift every later stratum's seed offsets.
        js = [j for j in js if j[0] != "/gen/v_twobugs8"]
        if not js:
            print("nothing to run: every job already has a graded row in the DB")
        else:
            hm.run_jobs("gen", js, a.parallel, a.cap)
    if a.run or a.test or a.report:
        report()


if __name__ == "__main__":
    main()
