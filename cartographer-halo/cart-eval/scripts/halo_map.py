"""Halo mapping experiments on Qwen/Qwen3.8-27B (Nebius, NVFP4 serverless) and the frozen exam.

Run from ~/halo-comp/cart-eval (the Halo test copy; the Cartographer repo itself stays frozen).

  A  fairness   Is the cross-file gap the model, or our harness rules (20 calls, 1 call per turn)?
                Same 40 repositories, two configs (4 files; the SAME program in 1 file), two conditions:
                  strict: budget 20, one call per turn (the rules every earlier run used)
                  open:   budget 150, up to 8 calls per turn
                Why 150 settles it in one run: the largest repository here has 4 files. Reading every file
                twice, searching, editing and running the tests is under 20 calls; 150 is more than 7x that.
                An episode that still runs out at 150 is looping, which is a model failure, not a budget one.
  B  hint ladder  Which step breaks: finding the file, finding the function, or fixing once it sees the code?
                h0 none, h1 the file, h2 the file and the function, h3 h2 plus the file's text in the prompt.
  C  difficulty sweep  Where it breaks: one knob at a time from the 4-file base, 25 repositories per cell.
  D  exam       200 repositories from reserved seeds (never used for training data), frozen as a manifest
                with a hash of every file. NOT run here: the official base number must come from the same
                full-precision serving stack as the trained model (Nebius serves this model in 4-bit).

STALL RULE (added after the smoke run, before any A data; applies whenever budget > 20):
  once every file on the bug's path has been read, 25 consecutive calls with no successful edit end the
  episode as a FAIL; each stall is logged to results/halo-map/stalls.jsonl. Smoke run at budget 150: Qwen
  read one file 59 times / ran 116 distinct searches without ever editing ($0.5-3 per episode).

PRE-REGISTERED budget rule for B and C (written before any A result exists):
  budget = the smallest of (30, 40, 60, 80, 100, 150) that is >= 1.25 x the most tool calls any PASSING
  open-condition episode in A used (both configs). No passes -> 150. Calls per turn stay at 8.

Usage:
  python scripts/halo_map.py --dry            # compose every task, report generation failures, no API
  python scripts/halo_map.py --smoke          # one episode per A condition
  python scripts/halo_map.py --stage all      # A, then B and C at the rule's budget, then write D
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cartographer.codeworld.generate import GenerationFailed  # noqa: E402
from cartographer.repo.compose import RepoParams, compose  # noqa: E402
from cartographer.repo.evaluator import RepoFixEvaluator, params_from_config, task_seed  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
DB = "results/halo-map.sqlite"
OUT = "results/halo-map"

BASE = dict(n_modules=4, bug_distance=1, fanout=2, inline_p=0.25, n_bugs=1, hidden_inputs=4, n_statements=8)
CTRL = dict(BASE, n_modules=1, n_funcs=8)  # the SAME program as BASE at n_funcs 8, all in one file
CTRL4 = dict(BASE, n_funcs=8)  # ...and spread over 4 files (control ray's other end)

MAP_SEEDS = list(range(1000, 1040))
SWEEP_SEEDS = list(range(2000, 2025))
EXAM_SEED_START = 900000  # reserved block 900000-909999: exam only, never training data
TRAIN_SEED_NOTE = "training data must use trial seeds < 900000"

CELLS = {
    "base": dict(BASE),
    "mod8": dict(BASE, n_modules=8),
    "mod12": dict(BASE, n_modules=12),
    "dist3": dict(BASE, bug_distance=3, n_modules=8),
    "dist6": dict(BASE, bug_distance=6, n_modules=12),
    "lookalike": dict(BASE, lookalike_names=1),
    "clone": dict(BASE, clone_trap=1),
    "distractors": dict(BASE, distractor_modules=2),
    "two_bugs": dict(BASE, n_bugs=2),
}
EXAM_CELLS = ["base", "mod8", "mod12", "dist3", "lookalike", "clone", "distractors", "two_bugs"]  # 8 x 25
BUDGET_LADDER = (30, 40, 60, 80, 100, 150)
STAGE_CAPS = {"A": 35.0, "B": 20.0, "C": 35.0}  # USD, at Nebius list price (cache discounts ignored)


# -- hints and per-turn calls, applied to the environment before each episode ------------------------

def hint_text(task, level: int) -> str:
    if level <= 0:
        return ""
    f = f"{task.bug_module}.py"
    if level == 1:
        return f"\n\nHint: the bug is in `{f}`."
    fn = task.func_names[task.carrier]
    out = f"\n\nHint: the bug is in the function `{fn}` in `{f}`."
    if level >= 3:
        out += f"\n\nHere is `{f}` as it is now:\n```python\n{task.files[f]}```"
    return out


STALL_K = 25  # pre-registered after the smoke run (2026-12-03), before any A data
STALL_LOG = f"{OUT}/stalls.jsonl"
_stall_lock = __import__("threading").Lock()


def install_stall_rule(env, task, config):
    """Once every file on the bug's path has been read, STALL_K consecutive calls without a successful
    edit end the episode (the budget is cut to the calls made, so it ends as budget_exhausted -> FAIL).
    Any successful edit resets the count. Smoke run: at budget 150 Qwen read one file 59 times, or ran
    116 searches, with no edit; each such episode cost $0.5-3."""
    path_files = {f"{m}.py" for m in task.path_modules}
    st = {"since": 0, "read": set(), "stalled_at": None}
    orig = env.step

    def step(tool, args):
        r = orig(tool, args)
        s = env.steps[-1]
        if s.tool in ("edit_file", "write_file") and s.ok:
            st["since"] = 0
        else:
            if s.tool == "read_file" and s.ok:
                st["read"].add(str(s.args.get("path")))
            if path_files <= st["read"]:
                st["since"] += 1
        if st["since"] >= STALL_K and st["stalled_at"] is None and env.call_budget > len(env.steps):
            st["stalled_at"] = len(env.steps)
            env.call_budget = len(env.steps)
            with _stall_lock, open(STALL_LOG, "a") as f:
                f.write(json.dumps(dict(cfg={k: v for k, v in config.items()}, task_seed=task.seed,
                                        stalled_at=st["stalled_at"])) + "\n")
        return r
    env.step = step


def on_task(env, task, config):
    env.max_calls_per_turn = int(config.get("per_turn", 1))
    if int(config.get("tool_budget", 20)) > 20:
        install_stall_rule(env, task, config)
    extra = hint_text(task, int(config.get("hint", 0)))
    if extra:
        orig = env.opening_messages

        def opening():
            msgs = orig()
            msgs[1] = dict(msgs[1], content=msgs[1]["content"] + extra)
            return msgs
        env.opening_messages = opening


# -- running ---------------------------------------------------------------------------------------

def client():
    from cartographer.exec.client import NEBIUS, Client
    from cartographer.exec.keys import load_keys
    return Client(NEBIUS, load_keys()["nebius"])


def run_jobs(stage: str, jobs: list, parallel: int, cap: float):
    """jobs: (suffix, config, trial_seed). Returns the evaluator."""
    from cartographer.store.store import ResultsStore
    # seed-major order: if the cost cap stops a stage early, every condition loses the same seeds,
    # so the comparison stays paired instead of the last conditions getting nothing
    jobs = sorted(jobs, key=lambda j: (j[2], j[0]))
    # 2026-12-04: every paid run needs an active settings sheet with a fresh pre-flight pass (halo_settings.py)
    import halo_settings
    hz = halo_settings.require_active()["harness"]
    store = ResultsStore(DB)
    ev = RepoFixEvaluator(client(), MODEL, store, f"map-qwen-{stage}", cap, base=RepoParams(),
                          max_tokens=hz["max_tokens"], protocol="native", episode_wall_s=hz["episode_wall_s"],
                          retry_max_tokens=hz["retry_max_tokens"] or None, on_task=on_task)
    t0 = time.time()
    done = [0]

    def one(job):
        suffix, config, seed = job
        try:
            ev(config, seed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the stage
            print(f"[{stage}] EXC {suffix} {seed}: {e!r}", flush=True)
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"[{stage}] {done[0]}/{len(jobs)} spent=${ev.spent_usd:.2f} {int(time.time() - t0)}s", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, jobs))
    print(f"[{stage}] finished {len(jobs)} jobs spent=${ev.spent_usd:.2f} capped={ev.capped}", flush=True)
    return ev


def records(run_prefix: str) -> list[dict]:
    import sqlite3
    c = sqlite3.connect(DB)
    rows = c.execute("select run_id, verdict, verifier_detail, task_seed, trial_seed, cost_usd, latent_params "
                     "from experiments where run_id like ?", (run_prefix + "%",)).fetchall()
    out = []
    for run_id, verdict, detail, tseed, trial, cost, latent in rows:
        kv = dict(p.split("=", 1) for p in (detail or "").split(";") if "=" in p)
        budget = int(json.loads(latent or "{}").get("tool_budget", 0))
        if kv.get("outcome") == "budget_exhausted" and budget > 20 and int(kv.get("n_calls", 0)) < budget:
            kv["outcome"] = "stalled"
        out.append(dict(cond=run_id[len(run_prefix):], verdict=verdict, kv=kv, trial=trial, cost=cost))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(p, 3), round(max(0, c - h), 3), round(min(1, c + h), 3))


def summarize(stage: str) -> dict:
    recs = records(f"map-qwen-{stage}")
    by = {}
    for r in recs:
        by.setdefault(r["cond"], []).append(r)
    out = {}
    for cond, rs in sorted(by.items()):
        scored = [r for r in rs if r["verdict"] in ("PASS", "FAIL")]
        k = sum(r["verdict"] == "PASS" for r in scored)
        fails = Counter(f"{r['kv'].get('outcome')}/{r['kv'].get('detail')}" for r in scored if r["verdict"] == "FAIL")
        calls_pass = sorted(int(r["kv"].get("n_calls", 0)) for r in scored if r["verdict"] == "PASS")
        right = [int(r["kv"].get("edited", "-").replace(".py", "") == r["kv"].get("bug_module")) for r in scored]
        out[cond] = dict(n=len(scored), errors=len(rs) - len(scored), pass_rate_ci95=wilson(k, len(scored)),
                         passes=k, fail_modes=dict(fails.most_common()), calls_used_by_passes=calls_pass,
                         edited_bug_file=round(sum(right) / len(right), 3) if right else None,
                         spent=round(sum(r["cost"] for r in rs), 3))
    return out


def chosen_budget(sumA: dict) -> int:
    calls = [c for cond, s in sumA.items() if cond.endswith("/open") for c in s["calls_used_by_passes"]]
    if not calls:
        return 150
    need = 1.25 * max(calls)
    return next((b for b in BUDGET_LADDER if b >= need), 150)


# -- stages ----------------------------------------------------------------------------------------

def jobs_A():
    conds = {"strict": dict(tool_budget=20, per_turn=1), "open": dict(tool_budget=150, per_turn=8)}
    cfgs = {"nav4": CTRL4, "ctrl1": CTRL}
    return [(f"/{cn}/{kn}", dict(cfg, **kc), s) for cn, cfg in cfgs.items() for kn, kc in conds.items()
            for s in MAP_SEEDS]


def jobs_B(budget: int):
    levels = [0, 1, 2, 3]  # h0 always: A's 4-file config pins n_funcs 8, so it is not this program
    return [(f"/h{h}", dict(BASE, tool_budget=budget, per_turn=8, hint=h), s) for h in levels for s in MAP_SEEDS]


def jobs_C(budget: int):
    return [(f"/{name}", dict(cfg, tool_budget=budget, per_turn=8), s) for name, cfg in CELLS.items()
            for s in SWEEP_SEEDS]


def compose_ok(config: dict, trial: int):
    p = params_from_config(RepoParams(), {k: v for k, v in config.items() if k not in ("per_turn", "hint")})
    try:
        return compose(p, task_seed(p, trial)), p
    except GenerationFailed:
        return None, p


def build_exam(budget: int | None) -> dict:
    items, seed = [], EXAM_SEED_START
    for cell in EXAM_CELLS:
        got = 0
        while got < 25:
            t, p = compose_ok(CELLS[cell], seed)
            if t is not None:
                h = hashlib.sha256(json.dumps(t.files, sort_keys=True).encode()).hexdigest()[:16]
                items.append(dict(cell=cell, config=CELLS[cell], trial_seed=seed, task_seed=t.seed,
                                  bug_module=t.bug_module, files_sha256_16=h))
                got += 1
            seed += 1
    return dict(model_under_test=MODEL, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), n=len(items),
                tool_budget=budget, per_turn=8, note=TRAIN_SEED_NOTE,
                rule="seeds walk up from 900000 per cell in order; a seed whose generation fails is skipped",
                items=items)


def dry():
    bad = Counter()
    total = 0
    for _, cfg, s in jobs_A() + jobs_B(60) + jobs_C(60):
        total += 1
        if compose_ok(cfg, s)[0] is None:
            bad[json.dumps({k: v for k, v in cfg.items() if k not in ("tool_budget", "per_turn", "hint")})] += 1
    print(f"composed {total} episodes' tasks; generation failures: {sum(bad.values())}")
    for k, v in bad.items():
        print("  ", v, k)
    ex = build_exam(None)
    print(f"exam: {ex['n']} items, seeds {ex['items'][0]['trial_seed']}..{ex['items'][-1]['trial_seed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "C", "D", "all"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.dry:
        return dry()
    if a.smoke:
        js = [j for j in jobs_A() if j[2] == MAP_SEEDS[0] and j[0].endswith("/open")]
        run_jobs("smoke2", js, len(js), 3.0)
        print(json.dumps(summarize("smoke2"), indent=1))
        return
    stages = ["A", "B", "C", "D"] if a.stage == "all" else [a.stage]
    budget = None
    if "A" in stages:
        run_jobs("A", jobs_A(), a.parallel, STAGE_CAPS["A"])
    if os.path.exists(DB) and records("map-qwen-A"):
        sA = summarize("A")
        budget = chosen_budget(sA)
        json.dump(dict(summary=sA, chosen_budget=budget, rule="see module docstring"),
                  open(f"{OUT}/A.json", "w"), indent=1)
        print(f"A done; pre-registered rule picks budget {budget}", flush=True)
    for st, fn in (("B", jobs_B), ("C", jobs_C)):
        if st in stages:
            run_jobs(st, fn(budget or 150), a.parallel, STAGE_CAPS[st])
            json.dump(dict(summary=summarize(st), budget=budget), open(f"{OUT}/{st}.json", "w"), indent=1)
            print(f"{st} done", flush=True)
    if "D" in stages:
        json.dump(build_exam(budget), open(f"{OUT}/exam-manifest.json", "w"), indent=1)
        print("D: exam manifest written", flush=True)


if __name__ == "__main__":
    main()
