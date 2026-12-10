"""Full-datagen trace re-run: the bf16 teacher (thinking ON + LINE nudge) WITH the trace tool, on our own Baseten
vLLM deployment, over EXACTLY halo_datagen.py's job list (224 jobs: 16 cycles x 14 strata, same seeds).

Two outputs from one paid pass:
  1. teacher demonstrations: every episode is saved in full to results/traces/trace-datagen/ (passes AND
     failures; the exporter filters, this script filters nothing)
  2. a teacher-level regression check: join on (kind, trial_seed) against the original Nebius 4-bit tool-off
     datagen rows (results/halo-datagen.sqlite, run_id 'map-qwen-gen/%'); every was-PASS -> now-FAIL is
     listed loudly as a REGRESSION

Job list: imported from halo_datagen (STRATA, SEED0, N_CYCLES, jobs(), test_jobs(), on_task) - never copied.
Run ids keep halo_datagen's suffixes under our own run name: map-qwen-tracegen/gen/<kind> (the original was
map-qwen-gen/gen/<kind>), so rows never collide. The smoke slice runs under map-qwen-tracegen-test/... so it
never mixes into the full run's report or resume.

Endpoint + settings: like scripts/halo_gate.py, this path builds the RepoFixEvaluator directly with
Client(modal_provider(<url ending /v1>), key) and does NOT go through hm.run_jobs, so it does NOT call
halo_settings.require_active() (whose stamp comes from the Nebius-wired preflight.py). The sheet is applied with
halo_settings.apply() (validation, request block applied to every call, HALO_TRACE_TOOL=1); the inline
endpoint_check() below is the pre-flight before any episode. It mirrors halo_gate.endpoint_check line for line
except: (a) the key comes from --key-file, not halo_gate's hard-coded Modal gate key, (b) --url already ends
in /v1, so /models is appended to it (halo_gate's version appends /v1/models), and (c) the reasoning assert
follows the sheet's `expect.reasoning` (TRUE here: thinking must be ON; halo_gate asserts zero reasoning
because its sheet is think-off).

Cost: Baseten bills GPU-minutes, not tokens. The evaluator's cost_usd is list-price token bookkeeping (same
served model name), which keeps the per-episode $1.50 guard and --cap meaningful; the REAL spend control is the
deployment (one H100, autoscale max 1) and deactivating it right after the run (baseten-serve/RUNBOOK.md).

  python3 scripts/halo_trace_datagen.py --dry
  python3 scripts/halo_trace_datagen.py --test --cap 3 --url https://model-X.api.baseten.co/environments/production/sync/v1
  python3 scripts/halo_trace_datagen.py --run --cap 60 --parallel 16 --url https://...
  python3 scripts/halo_trace_datagen.py --report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_datagen as hd  # noqa: E402  (STRATA/SEED0/N_CYCLES/jobs/test_jobs/on_task - the source of truth)
import halo_gate as hg  # noqa: E402  (MODEL; the endpoint-check pattern)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402
import halo_trace_pilot as tp  # noqa: E402  (n_trace_calls, VERDICT_NAMES)

# every import above sets hm.DB / hm.on_task at import time; ours win, set AFTER all of them
hm.DB = "results/halo-trace-datagen.sqlite"
hm.on_task = hd.on_task
SHEET = "settings/qwen-think-on-trace-baseten.json"
TRACE_DIR = os.path.join("results", "traces", "trace-datagen")
SOURCE_DB = "results/halo-datagen.sqlite"
RUN = "map-qwen-tracegen"          # full run: run_id = map-qwen-tracegen/gen/<kind>
RUN_TEST = "map-qwen-tracegen-test"  # smoke slice, kept apart from the full run's report and resume
MODEL = hg.MODEL


def read_key(path: str) -> str:
    with open(path) as fh:
        key = fh.readline().strip()
    assert key, f"empty key file {path}"
    return key


def post(url, body, key, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def endpoint_check(name, url, sheet, key):
    """Refuses the run unless this endpoint behaves exactly like the sheet expects (halo_gate pattern)."""
    base = url.rstrip("/")  # ends in /v1
    req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=900) as r:  # 900: the first request may wait on a scale-from-zero
        data = json.load(r)["data"]
    ids = [m["id"] for m in data]
    assert MODEL in ids, f"{name}: served models {ids} do not include {MODEL}"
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
    d = post(base + "/chat/completions", body, key)
    m = d["choices"][0]["message"]
    reasoning = len(m.get("reasoning_content") or m.get("reasoning") or "")
    calls = len(m.get("tool_calls") or [])
    print(f"[tracegen] {name} endpoint check: served_max_model_len={mml} reasoning_chars={reasoning} "
          f"tool_calls={calls}", flush=True)
    if sheet["expect"].get("reasoning"):
        assert reasoning > 0, f"{name}: NO reasoning with the think-on sheet (enable_thinking not passed through)"
    else:
        assert reasoning == 0, f"{name}: thinking leaked ({reasoning} chars) with a think-off sheet"
    assert calls >= 1, f"{name}: no tool call made in the endpoint check (tool parser broken?)"


def skip_done(js, run):
    """halo_datagen.skip_done's rule under OUR run name: a graded row, or a paid ERROR row, is finished work."""
    try:
        c = sqlite3.connect(hm.DB)
        done = {(r[0], r[1]) for r in c.execute(
            "select run_id, trial_seed from experiments where verdict != 'ERROR' or cost_usd > 0")}
        c.close()
    except sqlite3.Error:
        done = set()
    out = [j for j in js if (f"{run}{j[0]}", j[2]) not in done]
    if len(out) < len(js):
        print(f"[tracegen] skipping {len(js) - len(out)} already-finished jobs; {len(out)} remain", flush=True)
    return out


def run(run_name, js, url, key, hz, cap, parallel):
    """halo_gate.run_arm's evaluator construction + halo_map.run_jobs's seed-major order and progress lines."""
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    js = sorted(js, key=lambda j: (j[2], j[0]))
    ev = RepoFixEvaluator(Client(modal_provider(url.rstrip("/")), key), MODEL, ResultsStore(hm.DB), run_name, cap,
                          base=RepoParams(), max_tokens=hz["max_tokens"], protocol="native",
                          episode_wall_s=hz["episode_wall_s"], retry_max_tokens=hz["retry_max_tokens"] or None,
                          on_task=hd.on_task)
    t0, done = time.time(), [0]

    def one(job):
        suffix, config, seed = job
        try:
            ev(config, seed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the run
            print(f"[tracegen] EXC {suffix} {seed}: {e!r}", flush=True)
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"[tracegen] {done[0]}/{len(js)} spent=${ev.spent_usd:.2f} {int(time.time() - t0)}s", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, js))
    print(f"[tracegen] finished {len(js)} jobs spent=${ev.spent_usd:.2f} (list-equivalent) capped={ev.capped}",
          flush=True)


def _best(rows):
    """(kind, seed) -> verdict: the latest graded row wins; ERROR only when nothing was graded."""
    out = {}
    for rowid, run_id, verdict, seed in sorted(rows):
        k = (run_id.split("/")[-1], seed)
        if verdict in ("PASS", "FAIL") or out.get(k) not in ("PASS", "FAIL"):
            out[k] = verdict
    return out


def report():
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):  # never let sqlite3.connect create a stray empty DB
        print("no results yet")
        return
    c = sqlite3.connect(db)
    try:
        rows = list(c.execute("select rowid, run_id, verdict, trial_seed, cost_usd from experiments "
                              "where run_id like ?", (RUN + "/%",)))
        n_test = c.execute("select count(*) from experiments where run_id like ?", (RUN_TEST + "/%",)).fetchone()[0]
    except sqlite3.Error:
        rows, n_test = [], 0
    c.close()
    if n_test:
        print(f"(smoke slice: {n_test} rows under {RUN_TEST}/, not counted below)")
    if not rows:
        print("no results yet")
        return

    # per-kind PASS/FAIL/ERROR + list-price cost (all rows, retries included)
    per = {}
    for _, run_id, v, _, cost in rows:
        d = per.setdefault(run_id.split("/")[-1], Counter())
        d[v] += 1
        d["cost"] += cost or 0.0
    print(f"{'kind':12s} {'PASS':>5s} {'FAIL':>5s} {'ERROR':>5s} {'list $':>8s}")
    for k in sorted(per):
        d = per[k]
        print(f"{k:12s} {d['PASS']:5d} {d['FAIL']:5d} {d['ERROR']:5d} {d['cost']:8.2f}")
    tot = sum(per.values(), Counter())
    print(f"{'TOTAL':12s} {tot['PASS']:5d} {tot['FAIL']:5d} {tot['ERROR']:5d} {tot['cost']:8.2f}  "
          f"(list-price bookkeeping; real spend = Baseten GPU-minutes)")

    # trace-tool use, from the full trace records (halo_trace_pilot.n_trace_calls)
    eps = []
    for f in sorted(glob.glob(os.path.join(hs.ROOT, TRACE_DIR, "*.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("run_id", "")).startswith(RUN + "/"):
                continue
            v = tp.VERDICT_NAMES.get(str(r.get("verdict")), str(r.get("verdict")))
            eps.append((r["run_id"].split("/")[-1], v, tp.n_trace_calls(r)))
    print(f"\ntrace-tool use ({len(eps)} trace records):")
    for k in sorted({e[0] for e in eps}):
        ks = [e for e in eps if e[0] == k]
        print(f"  {k:12s} episodes {len(ks):3d}  with>=1 trace call {sum(e[2] >= 1 for e in ks):3d}  "
              f"total calls {sum(e[2] for e in ks):4d}")
    for v in ("PASS", "FAIL"):
        vs = [e for e in eps if e[1] == v]
        if vs:
            print(f"  {v}: {sum(e[2] >= 1 for e in vs)}/{len(vs)} episodes used trace, "
                  f"mean {sum(e[2] for e in vs) / len(vs):.2f} calls")
    if eps:
        print(f"  overall: {sum(e[2] >= 1 for e in eps)}/{len(eps)} = "
              f"{sum(e[2] >= 1 for e in eps) / len(eps):.0%} of episodes called trace at least once")

    # regression check vs the original Nebius 4-bit tool-off datagen (datagen rows only)
    src = sqlite3.connect(f"file:{os.path.join(hs.ROOT, SOURCE_DB)}?mode=ro", uri=True)
    old = _best(src.execute("select rowid, run_id, verdict, trial_seed from experiments "
                            "where run_id like 'map-qwen-gen/%'"))
    src.close()
    new = _best((r[0], r[1], r[2], r[3]) for r in rows)
    regressions, rescues, unchanged, err_graded, other = [], [], [], [], []
    for key in sorted(new):
        o, n = old.get(key), new[key]
        if o == "PASS" and n == "FAIL":
            regressions.append(key)
        elif o == "FAIL" and n == "PASS":
            rescues.append(key)
        elif o == "ERROR" and n in ("PASS", "FAIL"):
            err_graded.append((key, n))
        elif o is not None and o == n:
            unchanged.append(key)
        else:
            other.append((key, o, n))
    print(f"\nregression check vs {SOURCE_DB} (Nebius NVFP4, tool OFF), joined on (kind, trial_seed), "
          f"{len(new)} items:")
    print(f"  REGRESSIONS was-PASS -> now-FAIL : {len(regressions)}")
    for k, s in regressions:
        print(f"    !!! REGRESSION !!! {k} seed {s}: PASS on Nebius 4-bit without trace, FAIL now")
    print(f"  rescues     was-FAIL -> now-PASS : {len(rescues)}  {[f'{k}:{s}' for k, s in rescues]}")
    print(f"  unchanged                        : {len(unchanged)}  "
          f"(PASS {sum(old[k] == 'PASS' for k in unchanged)}, FAIL {sum(old[k] == 'FAIL' for k in unchanged)}, "
          f"ERROR {sum(old[k] == 'ERROR' for k in unchanged)})")
    print(f"  was-ERROR -> now-graded          : {len(err_graded)}  "
          f"(now PASS {sum(n == 'PASS' for _, n in err_graded)}, now FAIL {sum(n == 'FAIL' for _, n in err_graded)})")
    if other:
        print(f"  other (now ERROR, or no original row): {len(other)}  "
              f"{dict(Counter(f'{o}->{n}' for _, o, n in other))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="FULL OpenAI base ending in /v1, e.g. "
                    "https://model-X.api.baseten.co/environments/production/sync/v1")
    ap.add_argument("--key-file", default="env/baseten-api-key.txt", help="first line = Baseten API key")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--test", action="store_true", help="one job per exam kind (halo_datagen.test_jobs)")
    ap.add_argument("--cap", type=float, default=60.0, help="list-price USD cap (the --test cap is min(cap, 3))")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--dry", action="store_true", help="print the job list, spend nothing")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--sheet", default=SHEET, help="settings sheet (default: the Baseten sheet; settings/qwen-think-on-trace-modal.json for the Modal fallback)")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.run or a.test or a.dry:
        sheet = hs.apply(a.sheet, trace_dir=os.path.join(hs.ROOT, TRACE_DIR))
        hz = sheet["harness"]
        js = hd.jobs(hz=hz)  # EXACTLY halo_datagen's full list
        if a.dry:
            for suffix, cfg, seed in js:
                print(suffix, seed, {k: v for k, v in cfg.items() if k not in ("tool_budget", "per_turn")})
            print(f"{len(js)} jobs over {hd.N_CYCLES} cycles x {len(hd.STRATA)} strata; per-stratum:",
                  dict(Counter(s for s, _, _ in js)))
            print("run ids:", RUN + "/gen/<kind>", "| trace dir:", TRACE_DIR, "| DB:", hm.DB)
            print("trace gate HALO_TRACE_TOOL =", os.environ.get("HALO_TRACE_TOOL"))
            return
        assert a.url and a.url.rstrip("/").endswith("/v1"), "--url is required and must be the full base ending in /v1"
        key = read_key(a.key_file)
        os.makedirs(os.path.join(hs.ROOT, TRACE_DIR), exist_ok=True)
        if a.test:
            endpoint_check("baseten", a.url, sheet, key)
            run(RUN_TEST, hd.test_jobs(hz), a.url, key, hz, min(a.cap, 3.0), a.parallel)
        else:
            js = skip_done(js, RUN)
            if not js:
                print("nothing to run: every job already has a finished row in the DB")
            else:
                endpoint_check("baseten", a.url, sheet, key)
                run(RUN, js, a.url, key, hz, a.cap, a.parallel)
    if a.run or a.test or a.report:
        report()


if __name__ == "__main__":
    main()
