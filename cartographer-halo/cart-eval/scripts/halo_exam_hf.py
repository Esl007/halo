"""Thinking-ON ceiling arm of the official exam, via the Hugging Face router (HF credits), provider pinned to Nebius.

Same frozen 200-item exam manifest, same harness, same hardened grader, same nudge line as halo_eval.py; only the
endpoint and the sheet differ (settings/qwen-think-on-hf.json: thinking ON, maker's thinking-mode sampling).
A reference number for the writeup ("think-off base X% -> ours Y% vs think-on Z%"); not a judged arm.

Guards: inline endpoint check BEFORE any episode (reasoning must be present = enable_thinking reached Nebius
through the router, and a structured tool call must come back); run-level list-price cap (default $45, Nebius
token prices - HF passes provider prices through); resumable (graded episodes never re-run).

  python3 -I scripts/halo_exam_hf.py --check                 # endpoint check only (cents)
  python3 -I scripts/halo_exam_hf.py --run --limit 16        # small slice
  python3 -I scripts/halo_exam_hf.py --run                   # all 200
  python3 -I scripts/halo_exam_hf.py --report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_compare as hc  # noqa: E402
import halo_eval as he  # noqa: E402  (load_items / exam_jobs / pending / report: the official exam's own code)
import halo_settings as hs  # noqa: E402

SHEET = "settings/qwen-think-on-hf.json"
URL = "https://router.huggingface.co/v1"
MODEL_ID = "Qwen/Qwen3.8-27B:nebius"
KEY_FILE = "env/hf-token.txt"
DB = "results/halo-exam-hf-thinkon.sqlite"
PREFIX = "halo-exam-hf-thinkon"
TRACE_DIR = "results/traces/exam-hf-thinkon"


def key():
    return open(os.path.join(hs.ROOT, KEY_FILE)).readline().strip()


def endpoint_check(sheet):
    body = {"model": MODEL_ID, "max_tokens": 3000,
            "messages": [{"role": "system", "content": "Use the tool when it helps."},
                         {"role": "user", "content": "What is 1234 times 5678? Use the multiply tool."}],
            "tools": [{"type": "function", "function": {"name": "multiply", "description": "Multiply.",
                       "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                      "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
            **sheet["request"]}
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    reasoning = len(m.get("reasoning_content") or m.get("reasoning") or "")
    calls = len(m.get("tool_calls") or [])
    u = d.get("usage") or {}
    print(f"[hf-exam] endpoint check: provider-model={d.get('model')} reasoning_chars={reasoning} tool_calls={calls} "
          f"tokens in/out={u.get('prompt_tokens')}/{u.get('completion_tokens')}", flush=True)
    assert reasoning > 0, "NO reasoning: thinking did not reach the provider through the router - abort"
    assert calls >= 1, "no structured tool call - abort"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--cap", type=float, default=45.0, help="run-level list-price cap, USD")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    items = he.load_items(a.limit)
    if a.report:
        he.report(DB, PREFIX, items)
        return
    sheet = hs.apply(SHEET, trace_dir=os.path.join(hs.ROOT, TRACE_DIR))
    assert not os.environ.get("HALO_TRACE_TOOL"), "no trace tool on the exam"
    from cartographer.exec import pricing
    pricing.PRICES[MODEL_ID] = pricing.PRICES["Qwen/Qwen3.8-27B"]  # Nebius list prices; HF passes them through
    endpoint_check(sheet)
    if a.check:
        return
    hz = sheet["harness"]
    jobs = he.pending(he.exam_jobs(items, hz), DB, PREFIX)
    os.makedirs(os.path.join(hs.ROOT, TRACE_DIR), exist_ok=True)
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    ev = RepoFixEvaluator(Client(modal_provider(URL), key()), MODEL_ID, ResultsStore(DB), PREFIX, a.cap,
                          base=RepoParams(), max_tokens=hz["max_tokens"], protocol="native",
                          episode_wall_s=hz["episode_wall_s"], retry_max_tokens=hz["retry_max_tokens"] or None,
                          on_task=hc.on_task)
    t0, n = time.time(), [0]

    def one(job):
        suffix, config, tseed = job
        try:
            ev(config, tseed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001
            print(f"[hf-exam] EXC {suffix} {tseed}: {e!r}", flush=True)
        n[0] += 1
        if n[0] % 10 == 0:
            print(f"[hf-exam] {n[0]}/{len(jobs)} list ${ev.spent_usd:.2f} {int(time.time() - t0)} s", flush=True)

    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(one, jobs))
    print(f"[hf-exam] finished {len(jobs)} in {int(time.time() - t0)} s, list ${ev.spent_usd:.2f}, capped={ev.capped}",
          flush=True)
    he.report(DB, PREFIX, items)


if __name__ == "__main__":
    main()
