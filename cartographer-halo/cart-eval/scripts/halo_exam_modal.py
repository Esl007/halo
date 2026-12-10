"""The official 200-item exam against an ALREADY-RUNNING server of ours (Modal), any served model name, either sheet.

Reuses halo_eval.py's own pieces (items, jobs, resume guard, sampling-seed injection pattern, report) so every arm is
graded exactly like the judged eval_command; only the endpoint, the request model name and the sheet are chosen here:

  --served-name   Qwen/Qwen3.8-27B (base or sft3, whatever the server loaded) or policy-r3 (live LoRA on sft3)
  --sheet         settings/qwen-eval.json (thinking OFF, judged settings) or settings/qwen-think-on-modal-exam.json
  --expect-root   refuse to run unless /v1/models reports this weights root for --served-name (no wrong-model runs)

Results: results/halo-eval-<tag>.sqlite, run ids halo-eval-<tag>/<kind>, traces results/traces/eval-<tag>/ (same
layout as halo_eval.py, so `halo_eval.report` reads them). Resumable: graded episodes are never re-run.

  python3 -I scripts/halo_exam_modal.py --url URL --key-file K --tag base-s0 --seed 0 --expect-root /vol/qwen38
  python3 -I scripts/halo_exam_modal.py --report --tag base-s0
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
import halo_eval as he  # noqa: E402
import halo_settings as hs  # noqa: E402

BASE_NAME = "Qwen/Qwen3.8-27B"


def post(url, key, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def endpoint_check(url, key, name, sheet, expect_root):
    req = urllib.request.Request(url + "/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.load(r)["data"]
    m = {d["id"]: d for d in data}
    assert name in m, f"served models {list(m)} do not include {name}"
    root = m[name].get("root") or ""
    assert root.rstrip("/") == expect_root.rstrip("/"), f"{name} root is {root!r}, expected {expect_root!r} - wrong weights"
    mml = m.get(BASE_NAME, m[name]).get("max_model_len")
    assert mml is None or sheet["harness"]["max_tokens"] + 8192 <= mml, f"max_tokens too big for max_model_len {mml}"
    body = {"model": name, "max_tokens": 3000,
            "messages": [{"role": "system", "content": "Use the tool when it helps."},
                         {"role": "user", "content": "What is 1234 times 5678? Use the multiply tool."}],
            "tools": [{"type": "function", "function": {"name": "multiply", "description": "Multiply.",
                       "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                      "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
            **sheet["request"]}
    d = post(url + "/chat/completions", key, body)
    msg = d["choices"][0]["message"]
    reasoning = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
    calls = len(msg.get("tool_calls") or [])
    print(f"[exam] endpoint check {name}: root={root} reasoning_chars={reasoning} tool_calls={calls}", flush=True)
    if sheet["expect"]["reasoning"]:
        assert reasoning > 0, "think-on sheet but NO reasoning came back - abort"
    else:
        assert reasoning == 0, f"think-off sheet but {reasoning} reasoning chars leaked - abort"
    assert calls >= 1, "no structured tool call - abort"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="server base ending in /v1")
    ap.add_argument("--key-file")
    ap.add_argument("--served-name", default=BASE_NAME)
    ap.add_argument("--sheet", default="settings/qwen-eval.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect-root")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rerun-api-errors", action="store_true",
                    help="delete rows that ended in outcome=api_error (server/transport faults, not model failures) so they re-run")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    prefix, db = f"halo-eval-{a.tag}", f"results/halo-eval-{a.tag}.sqlite"
    items = he.load_items(a.limit)
    if a.report:
        he.report(db, prefix, items)
        return
    assert a.url and a.key_file and a.expect_root, "--url, --key-file and --expect-root are required for a run"
    url = a.url.rstrip("/")
    key = open(a.key_file).readline().strip()
    trace_dir = os.path.join(hs.ROOT, "results", "traces", f"eval-{a.tag}")
    sheet = hs.apply(a.sheet, trace_dir=trace_dir)
    assert not os.environ.get("HALO_TRACE_TOOL") and not os.environ.get("HALO_PROBE_TOOL"), "no extra tools on the exam"
    from cartographer.exec import client as cl
    from cartographer.exec import pricing
    cached = cl._halo_sheet_request(os.environ["HALO_SETTINGS"])
    cached["seed"] = a.seed
    sheet["request"]["seed"] = a.seed
    if a.served_name != BASE_NAME:
        pricing.PRICES[a.served_name] = pricing.PRICES[BASE_NAME]  # list-price bookkeeping only (own GPU)
    endpoint_check(url, key, a.served_name, sheet, a.expect_root)
    hz = sheet["harness"]
    if a.rerun_api_errors and os.path.exists(db):
        import sqlite3
        con = sqlite3.connect(db)
        k = con.execute("delete from experiments where verdict='ERROR' and verifier_detail like '%outcome=api_error%'").rowcount
        con.commit()
        con.close()
        print(f"[exam] {a.tag}: removed {k} api_error rows (infrastructure faults) - they re-run", flush=True)
    jobs = he.pending(he.exam_jobs(items, hz), db, prefix)
    os.makedirs(trace_dir, exist_ok=True)
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    ev = RepoFixEvaluator(Client(modal_provider(url), key), a.served_name, ResultsStore(db), prefix, he.CAP,
                          base=RepoParams(), max_tokens=hz["max_tokens"], protocol="native",
                          episode_wall_s=hz["episode_wall_s"], retry_max_tokens=hz["retry_max_tokens"] or None,
                          on_task=hc.on_task)
    t0, n, checked = time.time(), [0], [False]

    def one(job):
        suffix, config, tseed = job
        try:
            ev(config, tseed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the exam
            print(f"[exam] EXC {suffix} {tseed}: {e!r}", flush=True)
        if not checked[0] and cl.LAST_REQUEST:
            checked[0] = True
            print(f"[exam] request check: model={cl.LAST_REQUEST.get('model')} seed={cl.LAST_REQUEST.get('seed')} "
                  f"thinking={cl.LAST_REQUEST.get('chat_template_kwargs')}", flush=True)
        n[0] += 1
        if n[0] % 10 == 0:
            print(f"[exam] {a.tag} {n[0]}/{len(jobs)} {int(time.time() - t0)} s", flush=True)

    print(f"[exam] {a.tag}: {len(jobs)} to run, model={a.served_name}, sheet={a.sheet}, seed={a.seed}", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(one, jobs))
    print(f"[exam] {a.tag} finished {len(jobs)} in {int(time.time() - t0)} s", flush=True)
    he.report(db, prefix, items)


if __name__ == "__main__":
    main()
