"""Halo submission eval (`finetune.eval_command`): our frozen 200-repo exam, run by the judges themselves.

ONE self-contained command. It boots its own local vLLM server on the judge's GPU node, runs the frozen
exam (results/halo-map/exam-manifest.json: 8 kinds x 25 repos, reserved seeds 900000+, never training data)
through our harness and grader, and prints per-kind passes and `TOTAL <passes>/<n>`.

What judges need
  - one GPU node with `vllm` installed (a build that serves the Qwen3.8 hybrid architecture; we used the
    vllm/vllm-openai:qwen38 image on one H100 80 GB, bf16)
  - a clean checkout of this repo (the eval code, settings sheet and exam manifest are all in it)
  - the model to test as --model: the base `Qwen/Qwen3.8-27B` or our public HF checkpoint id / a local path
No Modal, no API tokens, no installs, nothing downloaded by this script (vLLM fetches --model from HF as
usual if it is not already cached). The api key below is a local endpoint gate, not a secret.

Serving: `vllm serve <model>` with the exact flags proven on our Modal H100s (modal-serve/serve_sft.py):
max-model-len 131072, max-num-seqs 64, language-model-only, auto tool choice with the qwen3_coder parser,
qwen3 reasoning parser. The SERVED NAME is always "Qwen/Qwen3.8-27B", whatever checkpoint is loaded: the
harness prices and configures by that name, so base and checkpoint differ only in the weights served.
Server output goes to results/halo-logs/vllm-<tag>.log; the server is always stopped when the script ends.

Settings: settings/qwen-eval.json (thinking OFF, maker's instruct sampling; identical to the gate's
qwen-think-off-modal.json except episode_cap_usd 5.0, so the cap is a pure runaway stop, never a grader)
is applied via halo_settings.apply(). Like scripts/halo_gate.py, this path does NOT call halo_settings.require_active()
(its stamp comes from the Nebius-wired preflight.py, which judges cannot run); instead endpoint_check()
(reused from halo_gate) is the inline preflight before any episode: model listed under the served name,
max_model_len headroom for the sheet's max_tokens, zero reasoning with the think-off sheet, and a working
structured tool call.

Sampling seed (--seed): injected into EVERY chat request. The client applies the active sheet's `request`
block to each call from an in-process cache (cartographer.exec.client._halo_sheet_request); after apply()
this script adds {"seed": <seed>} to that cached block (and to the sheet dict endpoint_check sends), so no
file under cartographer/ changes. The first episode's request is checked to carry the seed. Caveat: vLLM's
per-request seed fixes the sampling stream, but batching across parallel episodes can still make runs not
bit-identical; the 3 seeds are 3 samples of the same sampling settings, not exact replays.

Episodes: each exam item runs thinking-off with the one-line work-efficiently nudge (halo_compare.LINE,
line=1) through RepoFixEvaluator, wired exactly like halo_gate.run_arm; grading is automatic (verify_repo,
with the ground-truth gap check). Results: results/halo-eval-<tag>.sqlite, run ids halo-eval-<tag>/<kind>;
traces: results/traces/eval-<tag>/. A crashed run resumes: rerun the same command and already-graded
episodes are skipped, never re-run. The cost figures printed are list-price token accounting only (a local
GPU costs nothing per token); the sheet's per-episode cap ($5.0 list) stays on as a runaway stop only.
--limit N takes items round-robin across the 8 kinds (manifest order within a kind), so --limit 8 is one
item of every kind.

Examples (3 seeds each; the tag defaults to <model-basename>-s<seed>, one db per model x seed):
  python scripts/halo_eval.py --model Qwen/Qwen3.8-27B --seed 0
  python scripts/halo_eval.py --model Qwen/Qwen3.8-27B --seed 1
  python scripts/halo_eval.py --model Qwen/Qwen3.8-27B --seed 2
  python scripts/halo_eval.py --model <our-hf-checkpoint-id> --seed 0
  python scripts/halo_eval.py --model <our-hf-checkpoint-id> --seed 1
  python scripts/halo_eval.py --model <our-hf-checkpoint-id> --seed 2
  python scripts/halo_eval.py --model Qwen/Qwen3.8-27B --dry-run                    # offline: jobs + command
  python scripts/halo_eval.py --model X --url http://host:8000 --limit 8 --tag smoke  # 1 per kind, existing server
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_compare as hc  # noqa: E402  (LINE + on_task: per_turn and the nudge line)
import halo_gate as hg  # noqa: E402  (endpoint_check, KEY, MODEL)
import halo_map as hm  # noqa: E402  (EXAM_CELLS)
import halo_settings as hs  # noqa: E402

SHEET = "settings/qwen-eval.json"
MANIFEST = "results/halo-map/exam-manifest.json"
MODEL = hg.MODEL  # served name, always "Qwen/Qwen3.8-27B"
KEY = hg.KEY  # local endpoint gate only, not a credential
CAP = 1e9  # run-level list-price cap: effectively off on a local GPU (the per-episode sheet cap still applies)
BOOT_TIMEOUT_S = 1800
SERVING_TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "settings",
                                "qwen38-serving-template.jinja")


def vllm_cmd(model: str, port: int) -> list[str]:
    """The proven serve_sft.py flags, served name pinned, bound to localhost."""
    exe = shutil.which("vllm") or os.path.join(os.path.dirname(sys.executable), "vllm")
    return [
        exe, "serve", model,
        "--served-model-name", MODEL,
        "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", "1",
        "--max-model-len", "131072",
        "--max-num-seqs", "64",
        "--language-model-only",
        "--uvicorn-log-level=info",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--api-key", KEY,
        # The HF repo's chat_template.jinja carries training-only {% generation %} tags that kill vLLM at boot
        # (Rust frontend: parse error; Python frontend: silent zombie - modal-serve/VERIFIED.md). Always serve
        # with our stripped copy: identical to the official template minus those 2 tags (verified byte-equal
        # after the strip), so base and checkpoint render prompts exactly as in every measured run.
        "--chat-template", SERVING_TEMPLATE,
    ]


def wait_ready(proc: subprocess.Popen, base: str, log_path: str) -> None:
    t0 = time.time()
    while True:
        rc = proc.poll()
        if rc is not None:
            raise SystemExit(f"[eval] vllm serve EXITED rc={rc} before becoming ready; see {log_path}")
        try:
            req = urllib.request.Request(base + "/v1/models", headers={"Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    print(f"[eval] server ready after {int(time.time() - t0)} s", flush=True)
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        if time.time() - t0 > BOOT_TIMEOUT_S:
            raise SystemExit(f"[eval] server not ready after {BOOT_TIMEOUT_S} s; see {log_path}")
        time.sleep(10)


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    print("[eval] stopping vllm server", flush=True)
    try:
        os.killpg(proc.pid, signal.SIGTERM)  # vllm spawns engine workers; stop the whole group
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def apply_sheet(trace_dir: str, seed: int) -> dict:
    """Apply the think-off sheet, then put `seed` into the request block every chat call uses."""
    sheet = hs.apply(SHEET, trace_dir=trace_dir)
    from cartographer.exec import client as cl
    cached = cl._halo_sheet_request(os.environ["HALO_SETTINGS"])  # the dict chat_turn merges into each payload
    cached["seed"] = seed
    sheet["request"]["seed"] = seed  # endpoint_check sends sheet["request"] too
    sheet["sources"]["seed"] = "judge's --seed (halo_eval.py), injected per request; not part of the sheet file"
    assert cl._halo_sheet_request(os.environ["HALO_SETTINGS"]).get("seed") == seed
    return sheet


def load_items(limit: int | None) -> list[dict]:
    with open(MANIFEST) as fh:
        items = json.load(fh)["items"]
    if not limit:
        return items
    # round-robin across kinds (manifest order within a kind): --limit 8 = one item of every kind
    by_kind = {k: [it for it in items if it["cell"] == k] for k in hm.EXAM_CELLS}
    out, depth = [], 0
    while len(out) < limit and depth < max(len(v) for v in by_kind.values()):
        out += [v[depth] for v in by_kind.values() if depth < len(v)][:limit - len(out)]
        depth += 1
    return out


def exam_jobs(items: list[dict], hz: dict) -> list[tuple]:
    return [(f"/{it['cell']}", dict(it["config"], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"], line=1),
             it["trial_seed"]) for it in items]


def pending(jobs: list[tuple], db: str, prefix: str) -> list[tuple]:
    """halo_gate resume guard: a graded episode (or a paid ERROR row) is never re-run."""
    if not os.path.exists(db):  # connect() would create it (dry-run must write nothing)
        return jobs
    try:
        done = {(r[0], r[1]) for r in sqlite3.connect(db).execute(
            "select run_id, trial_seed from experiments where verdict != 'ERROR' or cost_usd > 0")}
    except sqlite3.Error:
        done = set()
    kept = [j for j in jobs if (prefix + j[0], j[2]) not in done]
    if len(kept) < len(jobs):
        print(f"[eval] skipping {len(jobs) - len(kept)} already-graded episodes; {len(kept)} remain", flush=True)
    return kept


def run(jobs: list[tuple], url: str, hz: dict, db: str, prefix: str, parallel: int, seed: int) -> None:
    from cartographer.exec import client as cl
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    # modal_provider builds chat URLs as base + "/chat/completions", so the base must end in /v1 (halo_gate)
    ev = RepoFixEvaluator(Client(modal_provider(url + "/v1"), KEY), MODEL, ResultsStore(db), prefix, CAP,
                          base=RepoParams(), max_tokens=hz["max_tokens"], protocol="native",
                          episode_wall_s=hz["episode_wall_s"], retry_max_tokens=hz["retry_max_tokens"] or None,
                          on_task=hc.on_task)
    t0, n_done, checked = time.time(), [0], [False]

    def one(job):
        suffix, config, tseed = job
        try:
            ev(config, tseed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the exam
            print(f"[eval] EXC {suffix} {tseed}: {e!r}", flush=True)
        if not checked[0] and cl.LAST_REQUEST:
            checked[0] = True
            got = cl.LAST_REQUEST.get("seed")
            print(f"[eval] request seed check: sent seed={got} (want {seed})", flush=True)
            if got != seed:
                print("[eval] !! WARNING: the sampling seed did NOT reach the request", flush=True)
        n_done[0] += 1
        if n_done[0] % 10 == 0:
            print(f"[eval] {n_done[0]}/{len(jobs)} {int(time.time() - t0)} s", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, jobs))
    print(f"[eval] finished {len(jobs)} episodes in {int(time.time() - t0)} s "
          f"(list-equivalent ${ev.spent_usd:.2f}, not a real cost)", flush=True)


def report(db: str, prefix: str, items: list[dict]) -> None:
    want = {(it["cell"], it["trial_seed"]) for it in items}
    res = {}
    try:
        if not os.path.exists(db):
            raise sqlite3.Error("no db yet")
        rows = sqlite3.connect(db).execute(
            "select run_id, verdict, trial_seed from experiments where run_id like ?", (prefix + "/%",)).fetchall()
    except sqlite3.Error:
        rows = []
    rank = {"PASS": 2, "FAIL": 1}
    for run_id, verdict, tseed in rows:
        key = (run_id[len(prefix) + 1:], tseed)
        if key in want and rank.get(verdict, 0) >= rank.get(res.get(key), 0):
            res[key] = verdict  # a graded row wins over a stale zero-cost ERROR row
    print(f"\n{'kind':12s} {'pass':>8s} {'errors':>7s}")
    for kind in hm.EXAM_CELLS:
        n = sum(1 for c, _ in want if c == kind)
        if not n:
            continue
        p = sum(1 for (c, _), v in res.items() if c == kind and v == "PASS")
        e = sum(1 for (c, _), v in res.items() if c == kind and v == "ERROR")
        print(f"{kind:12s} {f'{p}/{n}':>8s} {e:>7d}")
    passes = sum(v == "PASS" for v in res.values())
    missing = len(want) - len(res)
    print(f"\nTOTAL {passes}/{len(want)}" + (f"   ({missing} items have no result row)" if missing else ""))


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(s.rstrip("/")) or s).strip("-").lower()


def main():
    ap = argparse.ArgumentParser(description="Halo frozen-exam eval: serve --model locally with vLLM, run the "
                                             "200-repo exam with our grader, print the score.")
    ap.add_argument("--model", required=True, help="HF id or local path to serve (base or our checkpoint)")
    ap.add_argument("--url", help="use this already-running OpenAI-compatible server instead of booting one "
                                  "(must serve the name Qwen/Qwen3.8-27B with our api key)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed sent with every request")
    ap.add_argument("--limit", type=int, help="N exam items only, round-robin across the 8 kinds (smoke runs; 8 = one per kind)")
    ap.add_argument("--parallel", type=int, default=6, help="episodes in flight")
    ap.add_argument("--port", type=int, default=8000, help="port for the local vLLM server")
    ap.add_argument("--tag", help="result name (default <model-basename>-s<seed>)")
    ap.add_argument("--dry-run", action="store_true", help="offline: print jobs, vllm command and paths; no server")
    a = ap.parse_args()
    os.chdir(hs.ROOT)

    tag = a.tag or f"{slug(a.model)}-s{a.seed}"
    prefix = f"halo-eval-{tag}"
    db = f"results/halo-eval-{tag}.sqlite"
    trace_dir = os.path.join(hs.ROOT, "results", "traces", f"eval-{tag}")
    log_path = os.path.join(hs.ROOT, "results", "halo-logs", f"vllm-{tag}.log")
    cmd = vllm_cmd(a.model, a.port)

    sheet = apply_sheet(trace_dir, a.seed)
    hz = sheet["harness"]
    items = load_items(a.limit)
    jobs = exam_jobs(items, hz)

    if a.dry_run:
        print(f"[dry-run] model={a.model} tag={tag} seed={a.seed} sheet={SHEET}")
        print("[dry-run] first jobs (suffix, config, trial_seed):")
        for j in jobs[:5]:
            print(f"  {j[0]:13s} {j[2]}  {json.dumps(j[1])}")
        kinds = Counter(it["cell"] for it in items)
        print(f"[dry-run] {len(jobs)} items: " + ", ".join(f"{k} {kinds[k]}" for k in hm.EXAM_CELLS if k in kinds))
        print(f"[dry-run] still to run (resume guard): {len(pending(jobs, db, prefix))}")
        if a.url:
            print(f"[dry-run] would use existing server {a.url} (no vllm launch)")
        else:
            print(f"[dry-run] would run: {' '.join(cmd)}")
            print(f"[dry-run] server log: {log_path}")
        print(f"[dry-run] db: {db}  run ids: {prefix}/<kind>  traces: {trace_dir}")
        print(f"[dry-run] seed in active request block: {sheet['request'].get('seed')}")
        print("\nsettings:\n" + hs.table(sheet))
        return

    os.makedirs(trace_dir, exist_ok=True)
    todo = pending(jobs, db, prefix)
    if todo:
        proc = None
        try:
            if a.url:
                url = re.sub(r"/v1$", "", a.url.rstrip("/"))
            else:
                url = f"http://127.0.0.1:{a.port}"
                if not os.path.exists(cmd[0]):
                    raise SystemExit("[eval] `vllm` not found on PATH or next to this python; install it on "
                                     "the GPU node, or pass --url for an already-running server")
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                log = open(log_path, "a")
                print(f"[eval] launching: {' '.join(cmd)}\n[eval] server log: {log_path}", flush=True)
                # pin vLLM's Python frontend: the Rust (minijinja) frontend cannot render this template family
                env = dict(os.environ, VLLM_USE_RUST_FRONTEND="0", PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
                wait_ready(proc, url, log_path)
            hg.endpoint_check(tag, url, sheet)
            run(todo, url, hz, db, prefix, a.parallel, a.seed)
        finally:
            if proc is not None:
                stop(proc)
    else:
        print("[eval] every item already graded; server not needed", flush=True)
    print("\nsettings:\n" + hs.table(sheet))
    report(db, prefix, items)


if __name__ == "__main__":
    main()
