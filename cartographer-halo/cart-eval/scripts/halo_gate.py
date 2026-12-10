"""Gate eval: trained sft1 vs base Qwen3.8-27B, thinking OFF + nudge line, on 24 FRESH repos per arm.

Both arms run against OUR OWN Modal bf16 servers (same stack, same template, same parser), so the only
difference between arms is the LoRA fine-tune. Repos: the 8 exam kinds x trial seeds 120000-120002 - a fresh
block never used by training (100100-101613), the old stages (2000+), or the exam (900000+).

PRE-REGISTERED RULE, fixed before the run:
  sft1 passes - base passes >= +4 (of 24)   -> GATE PASSED: proceed to the exam phase (verifier hardening next)
  0 to +3                                   -> AMBER: diagnose the per-kind table before more spend
  < 0                                       -> RED: training hurt; stop and investigate
No further check follows from any outcome. Each endpoint must pass an inline check before any episode:
model listed, zero reasoning with thinking off, a structured tool call (the sheet's request block is applied
to every episode call by the client via HALO_SETTINGS).

Cost note: episodes are billed as GPU time, not tokens. The evaluator's dollar figures use list-price token
accounting (same served model name), which keeps the per-episode guard meaningful; the REAL spend control is
the servers' own limits (1 container each, 60 s scaledown, 3600 s timeout) plus the executor watching.

  python scripts/halo_gate.py --run --url-base https://... --url-sft https://...
  python scripts/halo_gate.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_compare as hc  # noqa: E402  (LINE + on_task)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402

hm.DB = "results/halo-gate.sqlite"
SHEET = "settings/qwen-think-off-modal.json"
MODEL = "Qwen/Qwen3.8-27B"  # both servers serve this name; arms differ by URL
KEY = "halo-smoke-7f3a91c2"
SEEDS = [120000, 120001, 120002]
RULE = "sft1 - base >= +4 of 24 -> proceed; 0..3 amber; <0 red"


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def endpoint_check(name, url, sheet):
    """Refuses the run unless this endpoint behaves exactly like the sheet expects."""
    base = url.rstrip("/")
    req = urllib.request.Request(base + "/v1/models", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)["data"]
    ids = [m["id"] for m in data]
    assert MODEL in ids, f"{name}: served models {ids} do not include {MODEL}"
    # sheet-vs-server consistency: 48 episodes 400-ed when the sheet asked for more output tokens than the
    # server's context (gate run 3, 2026-12-05). Fail HERE, before any episode, not as silent ERROR rows.
    mml = next((m.get("max_model_len") for m in data if m["id"] == MODEL), None)
    want = sheet["harness"]["max_tokens"]
    assert mml is None or want + 8192 <= mml, (
        f"{name}: sheet max_tokens {want} + 8k prompt headroom exceeds served max_model_len {mml}")
    body = {"model": MODEL, "max_tokens": 600,
            "messages": [{"role": "system", "content": "Use the tool when it helps."},
                         {"role": "user", "content": "What is 1234 times 5678? Use the multiply tool."}],
            "tools": [{"type": "function", "function": {"name": "multiply", "description": "Multiply.",
                       "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                      "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
            **sheet["request"]}
    d = post(base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions", body)
    m = d["choices"][0]["message"]
    reasoning = len(m.get("reasoning_content") or m.get("reasoning") or "")
    calls = len(m.get("tool_calls") or [])
    print(f"[gate] {name} endpoint check: reasoning_chars={reasoning} tool_calls={calls}", flush=True)
    assert reasoning == 0, f"{name}: thinking leaked ({reasoning} chars) with the think-off sheet"
    assert calls >= 1, f"{name}: no tool call made in the endpoint check"


def arm_jobs(arm, hz):
    out = []
    for kind in hm.EXAM_CELLS:
        for s in SEEDS:
            out.append((f"/{arm}/{kind}",
                        dict(hm.CELLS[kind], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"], line=1), s))
    out = sorted(out, key=lambda j: (j[2], j[0]))
    # resume guard (2026-12-05: the run was killed mid-arm at 31/48): a graded episode is never re-paid
    try:
        # a paid ERROR row (cost_capped episode) is finished work, not a job to re-buy - same rule as
        # halo_datagen's skip_done (the resume tripped on exactly this, 2026-12-05)
        done = {(r[0], r[1]) for r in sqlite3.connect(hm.DB).execute(
            "select run_id, trial_seed from experiments where verdict != 'ERROR' or cost_usd > 0")}
    except sqlite3.Error:
        done = set()
    kept = [j for j in out if (f"map-qwen-gate1-{arm}{j[0]}", j[2]) not in done]
    if len(kept) < len(out):
        print(f"[gate:{arm}] skipping {len(out) - len(kept)} already-graded episodes; {len(kept)} remain", flush=True)
    return kept


def run_arm(arm, url, hz, cap, parallel):
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    # modal_provider builds chat URLs as base + "/chat/completions", so the base must end in /v1
    # (all 48 gate-1 episodes 404'd without it, 2026-12-05)
    jobs = arm_jobs(arm, hz)
    if not jobs:
        print(f"[gate:{arm}] nothing to run (all graded)", flush=True)
        return
    ev = RepoFixEvaluator(Client(modal_provider(url.rstrip("/") + "/v1"), KEY), MODEL, ResultsStore(hm.DB),
                          f"map-qwen-gate1-{arm}", cap, base=RepoParams(), max_tokens=hz["max_tokens"],
                          protocol="native", episode_wall_s=hz["episode_wall_s"],
                          retry_max_tokens=hz["retry_max_tokens"] or None, on_task=hc.on_task)

    def one(job):
        suffix, config, seed = job
        try:
            ev(config, seed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the arm
            print(f"[gate:{arm}] EXC {suffix} {seed}: {e!r}", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, jobs))
    print(f"[gate:{arm}] finished {len(jobs)} jobs spent=${ev.spent_usd:.2f} (list-equivalent)", flush=True)


def report():
    c = sqlite3.connect(hm.DB)
    res = {}
    for run_id, verdict, seed in c.execute(
            "select run_id, verdict, trial_seed from experiments where run_id like 'map-qwen-gate1-%'"):
        arm, kind = run_id.split("/")[1], run_id.split("/")[2]
        res.setdefault(arm, {})[(kind, seed)] = verdict
    if not res:
        print("no results yet")
        return
    kinds = hm.EXAM_CELLS
    print(f"{'kind':12s} {'base':>12s} {'sft1':>12s}")
    totals = {}
    for arm in res:
        totals[arm] = sum(v == "PASS" for v in res[arm].values())
    for kind in kinds:
        row = []
        for arm in ("base", "sft1"):
            d = res.get(arm, {})
            p = sum(1 for (k, s), v in d.items() if k == kind and v == "PASS")
            n = sum(1 for (k, s), v in d.items() if k == kind)
            row.append(f"{p}/{n}")
        print(f"{kind:12s} {row[0]:>12s} {row[1]:>12s}")
    b, t = totals.get("base", 0), totals.get("sft1", 0)
    print(f"\nTOTAL base {b}/24  sft1 {t}/24  delta {t - b:+d}")
    verdict = ("GATE PASSED -> exam phase" if t - b >= 4 else
               "AMBER -> diagnose per-kind before more spend" if t - b >= 0 else
               "RED -> training hurt; stop")
    print(f"pre-registered rule [{RULE}]: {verdict}")
    if "sft2" in res:
        # sft2 is graded LIVE by the hardened grader; sft1's raw 14 included 2 fudges -> audited 12/24
        # (results/gate-audit.json, 2026-12-06). Rule fixed 2026-12-07 BEFORE any sft2 episode ran.
        s2 = totals["sft2"]
        per = "  ".join(f"{k} {sum(1 for (kk, s), v in res['sft2'].items() if kk == k and v == 'PASS')}/"
                        f"{sum(1 for (kk, s) in res['sft2'] if kk == k)}" for k in kinds)
        print(f"\nsft2 per kind: {per}")
        print(f"sft2 {s2}/24 vs sft1 audited 12/24 (base audited 1/24)")
        print("pre-registered sft2 rule [sft2 >= 12 -> sft2 becomes the candidate; < 12 -> keep sft1]: "
              + ("ADOPT sft2" if s2 >= 12 else "KEEP sft1"))
    if "sft3" in res:
        # rule fixed 2026-12-07 BEFORE any sft3 episode ran (FINDINGS: Round 3)
        s3 = totals["sft3"]
        per = "  ".join(f"{k} {sum(1 for (kk, s), v in res['sft3'].items() if kk == k and v == 'PASS')}/"
                        f"{sum(1 for (kk, s) in res['sft3'] if kk == k)}" for k in kinds)
        print(f"\nsft3 per kind: {per}")
        print(f"sft3 {s3}/24 vs sft2 {totals.get('sft2', '?')}/24")
        print("pre-registered sft3 rule [sft3 >= 17 -> adopt sft3; < 17 -> keep sft2]: "
              + ("ADOPT sft3" if s3 >= 17 else "KEEP sft2"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--url-base")
    ap.add_argument("--url-sft")
    ap.add_argument("--url-sft2", help="sft2 (bf16 r32 3ep, 135 lessons + self-imitation wins) server; runs ONLY "
                                       "the sft2 arm - base and sft1 are already graded on these 24 repos")
    ap.add_argument("--url-sft3", help="sft3 (round-3 targeted practice) server; runs ONLY the sft3 arm")
    ap.add_argument("--cap", type=float, default=8.0, help="list-equivalent cap per arm")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.run:
        sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, "results", "traces", "gate"))
        os.makedirs(os.path.join(hs.ROOT, "results", "traces", "gate"), exist_ok=True)
        hz = sheet["harness"]
        arms = ((("sft3", a.url_sft3),) if a.url_sft3 else (("sft2", a.url_sft2),) if a.url_sft2
                else (("base", a.url_base), ("sft1", a.url_sft)))
        for arm, url in arms:
            if not arm_jobs(arm, hz):
                print(f"[gate] {arm}: complete, server not needed", flush=True)
                continue
            assert url, f"--run needs --url-{'base' if arm == 'base' else 'sft'} (arm {arm} has episodes left)"
            endpoint_check(arm, url, sheet)
            run_arm(arm, url, hz, a.cap, a.parallel)
    if a.run or a.report:
        report()


if __name__ == "__main__":
    main()
