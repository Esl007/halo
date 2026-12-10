"""Online GRPO on top of sft3: rollouts, rewards, advantages, export, metrics, stop rules, held-out test (thinking OFF,
nudge line, no trace tool). Trainer: modal-train/train_grpo.py (+ grpo_core.py). Round driver: scripts/run_grpo.sh.
Design decisions (2026-12-08 research, coordinator): DAPO-style loss, token-in/token-out sequences from vLLM's own
token ids, truncated importance sampling vs vLLM logprobs, untruncated temperature-1.0 rollouts.

Round n: the server serves policy r(n-1) (r0 = sft3; r>=1 = /vol/grpo/merged-r<n-1>, or a live LoRA policy-r<n-1>).
K fresh repos x G tries (default 32 x 8) sampled with settings/qwen-think-off-grpo.json (temp 1.0, top_p 1, top_k -1,
min_p 0, no penalties - the judged sheet otherwise) and graded LIVE by the hardened grader.
Reward: PASS = 1; FAIL (incl. tool-budget exhaustion, loops, fudges) and model-caused ERRORs (outside_subset, cap_hit
= a reply that ran past max_tokens) = 0 - Nebius: dropping long episodes loses the loop negatives. MASKED (no loss,
excluded from the group): infra stops (server api_error, cost_capped, generation_failed), the wall-clock timeout and
context overflow - an episode cut by our infra never teaches. Advantage = r - leave-one-out mean of the group's
other included rewards, no std normalisation (Dr.GRPO / DeepSWE); all-same groups are dropped (logged).
Every assistant turn's prompt token ids (stored as a delta vs the previous turn's prompt+completion), completion token
ids and per-token logprobs are recorded from vLLM (return_token_ids / logprobs) - REQUIRED for token-in/token-out
training and for the importance-sampling correction (GDN decode in vLLM is recurrent, training is chunkwise: the two
never match exactly).

Seed blocks (asserted): rounds 170000 + n*100 + slot (slot < 100, n <= 79), the paid trial 179000+, the FIXED held-out
set 180000 + i*100 + j (8 exam kinds x 25, never trained on). Never touched: datagen 100100-101613, gate 120000-2,
round-2 140100-141410, fresh-104 150000-151207, round-3 160000-169999, exam 900000+.

  python3 -I scripts/halo_grpo.py --selftest
  python3 -I scripts/halo_grpo.py --dry --round 1
  python3 -I scripts/halo_grpo.py --round 1 --run --url <base>/v1 --key-file <f> --expect-root /vol/qwen38-sft3
  python3 -I scripts/halo_grpo.py --round 1 --export          # -> results/grpo/rollouts-r1.jsonl + metrics-r1.json
  python3 -I scripts/halo_grpo.py --round 1 --report
  python3 -I scripts/halo_grpo.py --round 2 --check-stop      # stop rules vs round 1 (exit 3 = HALT)
  python3 -I scripts/halo_grpo.py --heldout --tag r0 --run --url <base>/v1 --key-file <f> --expect-root ...
  python3 -I scripts/halo_grpo.py --heldout --report          # sft3 (r0) vs every tested policy, per kind
  (--trial: the preflight-sized trial, own run id / seeds / export dir, never mixed into real rounds)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sqlite3
import sys
import threading
import urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_datagen as hd  # noqa: E402  (STRATA configs, on_task with the nudge LINE)
import halo_export as hx  # noqa: E402  (clean_messages: trace -> chat messages, args parsed, no reasoning)
import halo_map as hm  # noqa: E402
import halo_settings as hs  # noqa: E402
import halo_trace_datagen as td  # noqa: E402  (endpoint_check, skip_done, run)

hm.DB = "results/halo-grpo.sqlite"  # set AFTER every import (each sets its own)
hm.on_task = hd.on_task
SHEET_ROLLOUT = "settings/qwen-think-off-grpo.json"  # temp 1.0, untruncated, no penalties (rollouts only)
SHEET_EVAL = "settings/qwen-think-off-modal.json"    # the judged think-off sheet (held-out test)
RUN, RUN_TRIAL, RUN_HELD = "map-qwen-grpo", "map-qwen-grpo-trial", "map-qwen-grpo-heldout"
# FRESH set (2026-12-09): a second, never-seen 200-repo test (same 8 kinds x 25) on seeds 183000 + i*100 + j, used
# for NOTHING else - checks that the policy picked on the held-out set did not win by selection luck.
RUN_FRESH, SEED_FRESH0 = "map-qwen-grpo-fresh", 183000
TRACE_DIR_FRESH = os.path.join("results", "traces", "grpo-fresh")
TRACE_DIR = os.path.join("results", "traces", "grpo")
TRACE_DIR_TRIAL = os.path.join("results", "traces", "grpo-trial")
TRACE_DIR_HELD = os.path.join("results", "traces", "grpo-heldout")
EXPORT_DIR = os.path.join("results", "grpo")
EXPORT_DIR_TRIAL = os.path.join("results", "grpo-trial")

SEED_ROUND0, SEED_TRIAL0, SEED_HELD0 = 170000, 179000, 180000
USED_BLOCKS = [(100100, 101614), (120000, 120003), (140100, 141411), (150000, 151208), (160000, 170000),
               (900000, 10 ** 9)]
CFG = dict(hd.STRATA)
# Per-round mix (K=32 default), biased to kinds where sft3 is MID-RANGE (an all-same group has zero advantage = zero
# gradient): two_bugs 12, v_twobugs8 6, dist3 5, mod12 5, mod8 2, lookalike 1, distractors 1. sft3: fresh two_bugs
# 6/13, mod12 7/13, dist3 9/13, mod8 9/13; round-3 two_bugs 27%/attempt, v_twobugs8 17%. Saturated kinds (clone 13/13)
# buy nothing. Slot order matters: a smaller --k takes a prefix, which stays mixed. Oversampling slots (--min-mixed)
# continue from EXTRA (two-bug-heavy too).
MIX = ["two_bugs", "v_twobugs8", "dist3", "mod12", "two_bugs", "mod8", "two_bugs", "v_twobugs8", "dist3", "two_bugs",
       "mod12", "lookalike", "two_bugs", "v_twobugs8", "dist3", "two_bugs", "mod12", "two_bugs", "distractors",
       "v_twobugs8", "dist3", "two_bugs", "mod12", "mod8", "two_bugs", "v_twobugs8", "dist3", "two_bugs", "mod12",
       "two_bugs", "v_twobugs8", "two_bugs"]
EXTRA = ["two_bugs", "dist3", "v_twobugs8", "mod12", "two_bugs", "mod8", "two_bugs", "dist3"]
# Round 4+ (user 2026-12-08, overfitting guard): two-bug share 56% -> 34%, every exam kind present. two_bugs 7,
# v_twobugs8 4, mod12 5, dist3 4, mod8 3, lookalike 3, distractors 2, base 2, clone 2. Rounds 1-3 keep MIX.
MIX_R4 = ["two_bugs", "mod12", "dist3", "lookalike", "v_twobugs8", "mod8", "two_bugs", "base",
          "distractors", "mod12", "two_bugs", "clone", "dist3", "v_twobugs8", "lookalike", "two_bugs",
          "mod8", "mod12", "two_bugs", "base", "dist3", "v_twobugs8", "distractors", "two_bugs",
          "mod12", "lookalike", "clone", "mod8", "two_bugs", "dist3", "v_twobugs8", "mod12"]
assert len(MIX_R4) == 32


def mix_for(n):
    return MIX_R4 if n >= 4 else MIX

# --- reward mapping (Opus RL preconditions, FINDINGS "GRPO preconditions") ------------------------------------
V_PASS, V_FAIL, V_ERROR = "1", "2", "3"  # str(Verdict.value): PASS=1, FAIL=2, ERROR=3 (cartographer/store/schema.py)
CONTEXT_OVERFLOW = re.compile(r"context length|max_model_len|maximum context|too many tokens|prompt is too long|"
                              r"input tokens exceed|longer than the model", re.I)


def detail_map(rec):
    return dict(p.split("=", 1) for p in (rec.get("detail") or "").split(";") if "=" in p)


def reward(rec):
    """1.0 / 0.0, or None = excluded from the group (true infrastructure stop). Returns (reward, reason)."""
    v = str(rec.get("verdict"))
    dm = detail_map(rec)
    if dm.get("deadline_hit") == "1":
        return None, "infra:wall_clock"  # episode_wall_s / deadline: server speed, not the policy
    if v == V_PASS:
        return 1.0, "pass"
    if v == V_FAIL:
        return 0.0, "fail:" + str(rec.get("signature") or dm.get("detail") or "?").split(":")[0]
    if v == V_ERROR:
        sig = str(rec.get("signature") or dm.get("detail") or "")
        outcome = str(rec.get("outcome") or dm.get("outcome") or "")
        if sig.startswith("outside_subset"):
            return 0.0, "model_error:outside_subset"
        if outcome == "cap_hit" or sig == "cap_hit":
            return 0.0, "model_error:cap_hit"  # the reply ran past max_tokens: rambling is the policy's doing
        if outcome == "api_error" or sig == "api_error":
            err = str(dm.get("error") or rec.get("error") or "")
            if not err:  # the detail carries error=... only for api errors; fall back to the turn log
                err = " ".join(str(t.get("error") or "") for t in rec.get("turn_log") or [])
            if CONTEXT_OVERFLOW.search(err):
                return None, "masked:context_overflow"  # design 2026-12-08: masked, never taught as a negative
            return None, "infra:api_error"
        if outcome == "cost_capped" or sig == "cost_capped" or "cost_capped" in sig:
            return None, "infra:cost_capped"
        if "generation_failed" in sig or "cancelled" in sig or "deadline" in sig:
            return None, "infra:" + sig
        return None, "infra:unknown_error:" + (sig or outcome or "?")
    return None, f"infra:verdict_{v}"


def advantages(rewards):
    """rewards: list of float|None -> list of float|None (None = excluded). A_i = r_i - mean of the OTHER included
    rewards (leave-one-out baseline, no std normalisation). All-same or < 2 included -> no signal (all None)."""
    inc = [r for r in rewards if r is not None]
    if len(inc) < 2 or len(set(inc)) == 1:
        return [None] * len(rewards)
    tot, n = sum(inc), len(inc)
    return [None if r is None else r - (tot - r) / (n - 1) for r in rewards]


# --- jobs ------------------------------------------------------------------------------------------------------
def collides(seed):
    return any(lo <= seed < hi for lo, hi in USED_BLOCKS)


def round_jobs(n, hz, k=32, g=8, trial=False, extra_batch=None):
    """extra_batch=b -> the b-th oversampling batch (slots 32+8b .. 32+8b+7, kinds from EXTRA)."""
    assert 1 <= n <= 79, "round number out of range (seed block)"
    out = []
    if trial:
        slots = list(enumerate(["two_bugs", "mod12"][:k]))
    elif extra_batch is not None:
        slots = [(len(mix_for(n)) + 8 * extra_batch + i, kind) for i, kind in enumerate(EXTRA)]
        assert slots[-1][0] < 100, "oversampling ran out of seed slots for this round"
    else:
        slots = list(enumerate(mix_for(n)[:k]))
    for slot, kind in slots:
        seed = (SEED_TRIAL0 + slot) if trial else (SEED_ROUND0 + n * 100 + slot)
        for t in range(g):
            out.append((f"/r{n}/{kind}/g{t}", dict(CFG[kind], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"],
                                                    line=1), seed))
    seeds = {s for _, _, s in out}
    lo, hi = (SEED_TRIAL0, SEED_HELD0) if trial else (SEED_ROUND0, SEED_TRIAL0)
    assert all(lo <= s < hi and not collides(s) for s in seeds), "seed block collision"
    return out


def heldout_jobs(tag, hz, base=SEED_HELD0):
    assert re.fullmatch(r"[a-z0-9_-]+", tag), "tag must be a plain name like r0 / r3"
    out = []
    for i in range(25):
        for j, kind in enumerate(hm.EXAM_CELLS):
            out.append((f"/{tag}/{kind}", dict(hm.CELLS[kind], tool_budget=hz["tool_budget"], per_turn=hz["per_turn"],
                                               line=1), base + i * 100 + j))
    assert all(base <= s < base + 2500 and not collides(s) for _, _, s in out), "held-out seed collision"
    assert base in (SEED_HELD0, SEED_FRESH0) and not (base == SEED_FRESH0 and any(s < SEED_HELD0 + 2500 for _, _, s in out))
    return out


# --- raw token ids + per-token logprobs from vLLM (kept so trainer-side options stay open) ----------------------
# Recorded in THIS process only, by wrapping Client._post_with_retries: the judged harness code (client.py, the
# sheet, the settings hash) is untouched. The four extra request keys are vLLM chat-completion options; vLLM ignores
# fields it does not know (warns), so an older server degrades to "nothing recorded", never to a failed episode.
# One sidecar line per assistant turn: run_id, trial_seed, turn index, number of messages sent, the completion's token
# ids and logprobs, and the PROMPT token ids as a delta: lcp = longest common prefix with the previous turn's
# prompt+completion, delta = prompt[lcp:]. Nothing is lost (prompt_t = (prompt_{t-1}+completion_{t-1})[:lcp] + delta)
# and storage stays linear. lcp == prev_len means the server's re-render of the history reproduced the sampled tokens
# exactly (token-in/token-out holds for that turn); lcp < prev_len is logged as a re-render mismatch.
_TL = threading.local()
_SIDE_LOCK = threading.Lock()
LOGPROB_KEYS = {"logprobs": True, "top_logprobs": 0, "return_tokens_as_token_ids": True, "return_token_ids": True}


def install_logprob_recorder(sidecar_path):
    from cartographer.exec import client as cl
    orig = cl.Client._post_with_retries
    if getattr(orig, "_grpo_wrapped", False):
        return

    def patched(self, url, headers, body, timeout=cl.DEFAULT_READ_TIMEOUT_S):
        ep = getattr(_TL, "episode", None)
        n_msgs = None
        if ep is not None and url.endswith("/chat/completions"):
            p = json.loads(body)
            n_msgs = len(p.get("messages") or [])
            body = json.dumps({**p, **LOGPROB_KEYS}).encode("utf-8")
        status, raw, hdrs, kind = orig(self, url, headers, body, timeout)
        if ep is not None and n_msgs is not None and 200 <= status < 300:
            try:
                d = json.loads(raw)
                ch = d["choices"][0]
                lp = (ch.get("logprobs") or {}).get("content") or []
                ids = ch.get("token_ids") or [int(str(x.get("token", "")).split(":", 1)[1]) for x in lp
                                              if str(x.get("token", "")).startswith("token_id:")]
                _TL.turn = getattr(_TL, "turn", 0) + 1
                prompt = d.get("prompt_token_ids") or ch.get("prompt_token_ids")
                line = {"run_id": ep[0], "trial_seed": ep[1], "turn": _TL.turn, "n_msgs": n_msgs,
                        "token_ids": ids, "logprobs": [x.get("logprob") for x in lp],
                        "finish_reason": ch.get("finish_reason"), "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens")}
                if prompt:
                    prev = getattr(_TL, "prev_seq", None) or []
                    lcp = 0
                    for x, y in zip(prompt, prev):
                        if x != y:
                            break
                        lcp += 1
                    line.update({"prompt_len": len(prompt), "prev_len": len(prev), "lcp": lcp, "delta": prompt[lcp:]})
                    _TL.prev_seq = list(prompt) + list(ids)
                else:
                    line["prompt_ids_missing"] = True
                with _SIDE_LOCK, open(sidecar_path, "a") as fh:
                    fh.write(json.dumps(line) + "\n")
            except Exception as e:  # noqa: BLE001 - recording must never break an episode
                print(f"[grpo] logprob record skipped: {e!r}", flush=True)
        return status, raw, hdrs, kind

    patched._grpo_wrapped = True
    cl.Client._post_with_retries = patched


def run_episodes(run_name, js, url, key, hz, cap, parallel, record, model=None):
    """td.run, plus a per-thread episode id so the recorder knows which episode each turn belongs to."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from cartographer.exec.client import Client, modal_provider
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    js = sorted(js, key=lambda j: (j[2], j[0]))
    ev = RepoFixEvaluator(Client(modal_provider(url.rstrip("/")), key), model or td.MODEL, ResultsStore(hm.DB), run_name, cap,
                          base=RepoParams(), max_tokens=hz["max_tokens"], protocol="native",
                          episode_wall_s=hz["episode_wall_s"], retry_max_tokens=hz["retry_max_tokens"] or None,
                          on_task=hd.on_task)
    t0, done = time.time(), [0]

    def one(job):
        suffix, config, seed = job
        _TL.episode, _TL.turn, _TL.prev_seq = ((run_name + suffix, seed) if record else None), 0, []
        try:
            ev(config, seed, run_suffix=suffix)
        except Exception as e:  # noqa: BLE001 - one broken episode must not stop the round
            print(f"[grpo] EXC {suffix} {seed}: {e!r}", flush=True)
        finally:
            _TL.episode = None
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"[grpo] {done[0]}/{len(js)} {int(time.time() - t0)}s", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, js))
    print(f"[grpo] finished {len(js)} episodes in {int(time.time() - t0)}s", flush=True)


def sidecar_path(trace_dir):
    # NOT *.jsonl: every trace reader (ours, halo_export) globs *.jsonl and would read these lines as episodes
    return os.path.join(hs.ROOT, trace_dir, "vllm-logprobs.sidecar")


def load_sidecar(trace_dir):
    out = defaultdict(list)
    p = sidecar_path(trace_dir)
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                k = (r["run_id"], r["trial_seed"])
                if r["turn"] == 1:
                    out[k] = [r]  # a resumed re-run of the same episode restarts at turn 1: the last run wins
                else:
                    out[k].append(r)
    return out


# --- endpoint: the server must be serving the policy we think it is ---------------------------------------------
def check_root(url, key, expect_root):
    """vLLM lists the served model's path as `root`: a stale container still serving last round's weights would
    silently poison a whole round of rollouts. Refuse unless it is exactly the expected directory."""
    req = urllib.request.Request(url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.load(r)["data"]
    roots = [m.get("root") for m in data]
    print(f"[grpo] served roots: {roots}", flush=True)
    assert expect_root in roots, f"server serves {roots}, expected {expect_root} - refusing (stale container?)"


# --- server ops: adapter load/unload, canary, health + timed-generation probe -------------------------------------
CANARY_DIR = os.path.join("results", "grpo", "canary")
CANARY_MSGS = [{"role": "system", "content": "You are a careful Python engineer."},
               {"role": "user", "content": "In one paragraph, explain how you would find an off-by-one bug in a loop "
                                           "that sums a list, then name the fix."}]


def _post(url, body, key, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except ValueError:
        return {"text": raw.decode(errors="replace")}


def server_base(url):
    return url.rstrip("/")[:-3] if url.rstrip("/").endswith("/v1") else url.rstrip("/")


def load_adapter(url, key, name, path):
    """vLLM runtime LoRA load. Names are unique per round (policy-r<n>), never reused (vLLM #42125: a same-name reload
    reuses prefix-cache blocks computed with the OLD adapter) and never equal to the served base name (400)."""
    assert name != td.MODEL and re.fullmatch(r"policy-r\d+", name), "adapter name must be policy-r<n>"
    print(f"[grpo] load_lora_adapter {name} <- {path}: {_post(url.rstrip('/') + '/load_lora_adapter', {'lora_name': name, 'lora_path': path}, key)}")


def unload_adapter(url, key, name):
    print(f"[grpo] unload_lora_adapter {name}: {_post(url.rstrip('/') + '/unload_lora_adapter', {'lora_name': name}, key)}")


def canary_once(url, key, model):
    d = _post(url.rstrip("/") + "/chat/completions",
              {"model": model, "messages": CANARY_MSGS, "max_tokens": 48, "temperature": 0.0, "seed": 0,
               "logprobs": True, "top_logprobs": 0, "return_tokens_as_token_ids": True,
               "chat_template_kwargs": {"enable_thinking": False}}, key)
    lp = (d["choices"][0].get("logprobs") or {}).get("content") or []
    return [str(x.get("token")) for x in lp], [float(x.get("logprob")) for x in lp]


def canary(url, key, model, tag, must_differ_from):
    """Greedy 48 tokens + their logprobs on a fixed prompt. Run twice to measure same-weights noise; the policy must
    differ from every tag in must_differ_from (r0 = sft3, the previous round) by more than 5x that noise and 1e-3 -
    a server silently serving the base weights (reported for Qwen3.5 LoRA) fails here."""
    t1, l1 = canary_once(url, key, model)
    t2, l2 = canary_once(url, key, model)
    noise = max((abs(a - b) for a, b in zip(l1, l2)), default=0.0)
    os.makedirs(os.path.join(hs.ROOT, CANARY_DIR), exist_ok=True)
    json.dump({"tokens": t1, "logprobs": l1, "noise": noise},
              open(os.path.join(hs.ROOT, CANARY_DIR, f"{tag}.json"), "w"))
    ok = True
    for other in must_differ_from:
        p = os.path.join(hs.ROOT, CANARY_DIR, f"{other}.json")
        if not os.path.exists(p):
            print(f"[grpo] canary {tag}: no saved canary for {other} - cannot compare")
            ok = False
            continue
        o = json.load(open(p))
        n = min(len(o["logprobs"]), len(l1))
        same_tokens = o["tokens"][:n] == t1[:n]
        diff = max((abs(a - b) for a, b in zip(o["logprobs"][:n], l1[:n])), default=0.0)
        differs = (not same_tokens) or diff > max(5 * noise, 1e-3)
        print(f"[grpo] canary {tag} vs {other}: same tokens {same_tokens}, max |dlogp| {diff:.2e}, noise {noise:.2e} "
              f"-> {'DIFFERS' if differs else 'IDENTICAL'}")
        ok &= differs
    print(f"[grpo] canary {tag}: {'PASS' if ok else 'FAIL'}")
    return ok


def probe(url, key, model, min_tps=8.0):
    """/health, then a timed 200-token generation (a status page saying 'healthy' missed a wedged engine on
    2026-12-06; only a real timed generation proves the server is working)."""
    import time
    req = urllib.request.Request(server_base(url) + "/health", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        assert r.status == 200, f"/health {r.status}"
    t = time.time()
    d = _post(url.rstrip("/") + "/chat/completions",
              {"model": model, "messages": CANARY_MSGS, "max_tokens": 200, "temperature": 0.0, "ignore_eos": True,
               "chat_template_kwargs": {"enable_thinking": False}}, key)
    n = (d.get("usage") or {}).get("completion_tokens", 0)
    tps = n / max(time.time() - t, 1e-6)
    print(f"[grpo] probe: health 200, {n} tokens in {time.time() - t:.1f}s = {tps:.1f} tok/s (min {min_tps})")
    return n > 0 and tps >= min_tps


# --- export ----------------------------------------------------------------------------------------------------
def load_round_records(n, trial=False):
    run = RUN_TRIAL if trial else RUN
    recs = {}
    for f in sorted(glob.glob(os.path.join(hs.ROOT, TRACE_DIR_TRIAL if trial else TRACE_DIR, "*.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("run_id", ""))
            if rid.startswith(f"{run}/r{n}/") and "verdict" in r and "messages" in r:
                recs[(rid, r.get("trial_seed"))] = r  # a resumed re-run of the same episode: the last one wins
    return list(recs.values())


def episode_metrics(r):
    dm = detail_map(r)
    tl = r.get("turn_log") or []
    ctx = (tl[-1].get("tokens_in", 0) + tl[-1].get("tokens_out", 0)) if tl else 0
    return {"ctx_tokens": ctx, "out_tokens": sum(t.get("tokens_out", 0) for t in tl),
            "n_calls": int(dm.get("n_calls", 0) or 0), "call_cap": str(r.get("outcome")) == "budget_exhausted",
            "sig": str(r.get("signature") or dm.get("detail") or "")}


def round_groups(n, trial=False):
    groups = defaultdict(list)
    for r in load_round_records(n, trial):
        groups[(r["run_id"].split("/")[2], r["trial_seed"])].append(r)
    return groups


def mixed_groups(n, trial=False):
    return sum(any(a is not None for a in advantages([reward(r)[0] for r in rs]))
               for rs in round_groups(n, trial).values())


def export(n, trial=False, keep_no_signal=False):
    """keep_no_signal: also write all-same groups with advantage 0 (preflight measurement only - zero-advantage
    episodes carry no gradient, so real rounds never need them)."""
    groups = round_groups(n, trial)
    side = load_sidecar(TRACE_DIR_TRIAL if trial else TRACE_DIR)
    out, reasons, stats = [], Counter(), Counter()
    per_kind = defaultdict(Counter)
    em_all, tito = [], Counter()
    for (kind, seed), rs in sorted(groups.items()):
        rw = [reward(r) for r in rs]
        for (x, why), r in zip(rw, rs):
            reasons[why] += 1
            per_kind[kind]["n"] += 1
            per_kind[kind]["pass"] += int(x == 1.0)
            per_kind[kind]["masked"] += int(x is None)
            em = episode_metrics(r)
            em["two_bug"] = "two" in kind
            em_all.append(em)
        adv = advantages([x for x, _ in rw])
        if all(a is None for a in adv):
            stats["groups_no_signal"] += 1
            if not keep_no_signal:
                continue
            adv = [None if x is None else 0.0 for x, _ in rw]
        else:
            stats["groups_signal"] += 1
        for r, a, (x, why) in zip(rs, adv, rw):
            if a is None:
                continue
            msgs, prob = hx.clean_messages(r)
            if prob:
                stats["dropped_unrenderable"] += 1
                continue
            vt = side.get((r["run_id"], seed)) or []
            complete = bool(vt) and all(t.get("token_ids") and t.get("delta") is not None for t in vt)
            tito["episodes_with_tokens"] += int(complete)
            tito["turns"] += len(vt)
            tito["turns_rerender_mismatch"] += sum(t.get("lcp", 0) < t.get("prev_len", 0) for t in vt)
            tito["turns_prompt_ids_missing"] += sum(bool(t.get("prompt_ids_missing")) for t in vt)
            out.append({"messages": msgs, "tools": r.get("tools") or [], "adv": a, "reward": x,
                        "vllm_turns": [{k: t.get(k) for k in ("turn", "n_msgs", "token_ids", "logprobs", "finish_reason",
                                                              "prompt_len", "prev_len", "lcp", "delta",
                                                              "prompt_ids_missing")} for t in vt],
                        "meta": {"run_id": r["run_id"], "kind": kind, "trial_seed": seed, "task_seed": r.get("task_seed"),
                                 "round": n, "why": why, "settings_hash": r.get("settings_hash")}})
    d = os.path.join(hs.ROOT, EXPORT_DIR_TRIAL if trial else EXPORT_DIR)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"rollouts-r{n}.jsonl")
    with open(path, "w") as fh:
        for e in out:
            fh.write(json.dumps(e) + "\n")
    tb = [e for e in em_all if e["two_bug"]]
    n_eps = max(len(em_all), 1)
    metrics = {
        "round": n, "episodes": len(em_all), "groups": len(groups),
        "mixed_group_fraction": stats["groups_signal"] / max(len(groups), 1), **stats,
        "train_episodes": len(out), "pos": sum(e["adv"] > 0 for e in out), "neg": sum(e["adv"] < 0 for e in out),
        "pass_rate": sum(x == 1.0 for x in (reward(r)[0] for rs in groups.values() for r in rs)) / n_eps,
        "pass_rate_per_kind": {k: v["pass"] / max(v["n"], 1) for k, v in sorted(per_kind.items())},
        "per_kind": {k: dict(v) for k, v in sorted(per_kind.items())},
        "mean_ctx_tokens": sum(e["ctx_tokens"] for e in em_all) / n_eps,
        "mean_out_tokens": sum(e["out_tokens"] for e in em_all) / n_eps,
        "mean_tool_calls": sum(e["n_calls"] for e in em_all) / n_eps,
        "call_cap_share": sum(e["call_cap"] for e in em_all) / n_eps,
        "two_bug_stopped_after_one_fix_rate": (sum(e["sig"].startswith(("visible_fixed_hidden_broken", "fudged_pass"))
                                                   for e in tb) / max(len(tb), 1)),
        "two_bug_episodes": len(tb), "reasons": dict(reasons), "tito": dict(tito),
    }
    with open(os.path.join(d, f"metrics-r{n}.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(f"[grpo] round {n}: {len(em_all)} episodes in {len(groups)} groups; mixed {stats['groups_signal']} "
          f"({metrics['mixed_group_fraction']:.0%}), all-same {stats['groups_no_signal']}; train episodes {len(out)} "
          f"(+{metrics['pos']} / -{metrics['neg']}); dropped unrenderable {stats['dropped_unrenderable']}")
    print(f"[grpo] token-in/token-out: {tito['episodes_with_tokens']}/{len(out)} episodes complete; turns "
          f"{tito['turns']}, re-render mismatches {tito['turns_rerender_mismatch']}, prompt ids missing "
          f"{tito['turns_prompt_ids_missing']}")
    print(f"[grpo] pass {metrics['pass_rate']:.0%}; call-cap share {metrics['call_cap_share']:.0%}; two-bug "
          f"stopped-after-one-fix {metrics['two_bug_stopped_after_one_fix_rate']:.0%} of {len(tb)}; reasons {dict(reasons)}")
    for k, v in sorted(per_kind.items()):
        print(f"  {k:12s} pass {v['pass']:3d}/{v['n']:3d}  masked {v['masked']}")
    print(f"[grpo] wrote {path} and metrics-r{n}.json")
    return metrics


def check_stop(n, factor=3.0):
    """Stop rules (design 2026-12-08): HALT if round n's logprob mismatch or grad norm is > factor x round 1's, or if
    the newest held-out policy scores below sft3 (r0) on the paired held-out set. Exit code 3 = HALT."""
    d = os.path.join(hs.ROOT, EXPORT_DIR)
    halt = []

    def stats(k):
        p = os.path.join(d, f"stats-r{k}.json")
        return json.load(open(p)) if os.path.exists(p) else None
    s1, sn = stats(1), stats(n)
    if s1 and sn and n > 1:
        for key in ("mean_abs_logp_diff", "max_grad_norm"):
            a, b = s1.get(key), sn.get(key)
            if a and b and b > factor * a:
                halt.append(f"{key} r{n} {b:.4g} > {factor} x r1 {a:.4g}")
    elif n > 1:
        halt.append("trainer stats for r1 / this round missing (results/grpo/stats-r<k>.json) - cannot check")
    db = os.path.join(hs.ROOT, hm.DB)
    if os.path.exists(db):
        c = sqlite3.connect(db)
        rows = list(c.execute("select run_id, verdict, trial_seed from experiments where run_id like ?", (RUN_HELD + "/%",)))
        c.close()
        res = defaultdict(dict)
        for rid, v, sd in rows:
            res[rid.split("/")[1]][(rid.split("/")[2], sd)] = v
        tested = sorted((t for t in res if t != "r0" and t[1:].isdigit() and len(res[t]) >= 150), key=lambda t: int(t[1:]))
        if "r0" in res and tested:
            t = tested[-1]
            both = set(res["r0"]) & set(res[t])
            net = sum((res[t][k] == "PASS") - (res["r0"][k] == "PASS") for k in both)
            print(f"[grpo] check-stop: held-out {t} vs r0 net {net:+d} on {len(both)} paired repos")
            if net < 0:
                halt.append(f"held-out {t} below sft3 (net {net:+d})")
    print("[grpo] check-stop:", "HALT - " + "; ".join(halt) if halt else "OK")
    return not halt


# --- reports ---------------------------------------------------------------------------------------------------
def round_report(n, trial=False):
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    run = RUN_TRIAL if trial else RUN
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict from experiments where run_id like ?", (f"{run}/r{n}/%",)))
    c.close()
    per = defaultdict(Counter)
    for rid, v in rows:
        per[rid.split("/")[2]][v] += 1
    for k in sorted(per):
        d = per[k]
        print(f"{k:12s} PASS {d['PASS']:3d} / {sum(d.values()):3d}  ERROR {d['ERROR']}")
    tot = sum(per.values(), Counter())
    print(f"round {n} TOTAL PASS {tot['PASS']} / {len(rows)}  ({tot['PASS'] / max(len(rows), 1):.0%})")


def heldout_report(run=RUN_HELD):
    db = os.path.join(hs.ROOT, hm.DB)
    if not os.path.exists(db):
        print("no results yet")
        return
    c = sqlite3.connect(db)
    rows = list(c.execute("select run_id, verdict, trial_seed from experiments where run_id like ?", (run + "/%",)))
    c.close()
    print(f"set: {run}")
    res = defaultdict(dict)
    for rid, v, s in rows:
        tag, kind = rid.split("/")[1], rid.split("/")[2]
        res[tag][(kind, s)] = v
    tags = sorted(res, key=lambda t: (t != "r0", t))
    print(f"{'kind':12s} " + " ".join(f"{t:>9s}" for t in tags))
    for kind in hm.EXAM_CELLS:
        cells = []
        for t in tags:
            d = {k: v for k, v in res[t].items() if k[0] == kind}
            cells.append(f"{sum(v == 'PASS' for v in d.values())}/{len(d)}")
        print(f"{kind:12s} " + " ".join(f"{x:>9s}" for x in cells))
    print(f"{'TOTAL':12s} " + " ".join(f"{sum(v == 'PASS' for v in res[t].values()):>4d}/{len(res[t]):<4d}" for t in tags))
    if "r0" in res:
        for t in tags:
            if t == "r0":
                continue
            both = set(res["r0"]) & set(res[t])
            win = sum(res[t][k] == "PASS" and res["r0"][k] != "PASS" for k in both)
            loss = sum(res[t][k] != "PASS" and res["r0"][k] == "PASS" for k in both)
            print(f"paired vs sft3 (r0) on {len(both)} shared repos: {t} wins {win}, loses {loss}, net {win - loss:+d}")
    print("pre-registered adoption rule [policy replaces sft3 only if net >= +6 of 200 paired AND two_bugs not lower "
          "AND no other kind drops by more than 3]")


# --- selftest (offline, free) ----------------------------------------------------------------------------------
def selftest():
    def rec(v, sig="", outcome="stopped_short", extra=""):
        return {"verdict": v, "signature": sig, "outcome": outcome,
                "detail": f"kind=repo_fix;outcome={outcome};detail={sig}{extra}"}
    cases = [
        (rec("1", "pass"), 1.0), (rec("2", "visible_fixed_hidden_broken"), 0.0),
        (rec("2", "fudged_pass:bug_file_diverges"), 0.0), (rec("2", "no_change", "budget_exhausted"), 0.0),
        (rec("3", "outside_subset:while", "stopped_short"), 0.0), (rec("3", "cap_hit", "cap_hit"), 0.0),
        (rec("3", "api_error", "api_error", ";error=HTTP 400: This model's maximum context length is 131072"), None),
        (rec("3", "api_error", "api_error", ";error=HTTP 502 Bad Gateway"), None),
        (rec("3", "cost_capped", "cost_capped"), None),
        ({"verdict": "3", "detail": "kind=repo_fix;campaign=1;detail=cost_capped;cost_capped=1"}, None),
        ({"verdict": "3", "detail": "kind=repo_fix;campaign=1;detail=generation_failed"}, None),
        (rec("2", "visible_fixed_hidden_broken", extra=";deadline_hit=1"), None),
        (rec("1", "pass", extra=";deadline_hit=1"), None),
    ]
    bad = 0
    for r, want in cases:
        got, why = reward(r)
        ok = got == want
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} verdict={r['verdict']} {r.get('signature', '')[:30]:30s} -> {got} ({why})")
    # leave-one-out: [1,0,0,1] -> 1 - 1/3, 0 - 2/3, ...; [1,None,0,0] -> 1 - 0, None, 0 - 1/2, 0 - 1/2
    for rw, want in [([1, 0, 0, 1], [2 / 3, -2 / 3, -2 / 3, 2 / 3]), ([1, 1, 1], [None] * 3), ([0, None, 0], [None] * 3),
                     ([1, None, 0, 0], [1.0, None, -0.5, -0.5]), ([None], [None])]:
        got = advantages(rw)
        ok = all((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)
                 for a, b in zip(got, want))
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} advantages {rw} -> {got}")
    # real data: map every round-3 trace through the reward and the export conversion
    n_ok, n_drop, why = 0, 0, Counter()
    for f in glob.glob(os.path.join(hs.ROOT, "results", "traces", "round3", "*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            x, w = reward(r)
            why[w.split(":")[0] + ":" + (w.split(":")[1] if ":" in w else "")] += 1
            msgs, prob = hx.clean_messages(r)
            if prob or not any(m.get("role") == "assistant" for m in msgs):
                n_drop += 1
            else:
                n_ok += 1
    print(f"  round-3 traces: renderable {n_ok}, unrenderable {n_drop}; reward reasons {dict(why)}")
    # seed blocks
    hz = {"tool_budget": 60, "per_turn": 8}
    allseeds = {s for n in range(1, 80) for _, _, s in round_jobs(n, hz)} | \
               {s for n in range(1, 80) for b in range(8) for _, _, s in round_jobs(n, hz, extra_batch=b)} | \
               {s for _, _, s in round_jobs(1, hz, trial=True)} | {s for _, _, s in heldout_jobs("r0", hz)}
    clash = [s for s in allseeds if collides(s)]
    bad += bool(clash)
    print(f"  seeds: {len(allseeds)} distinct over rounds 1-79 + trial + held-out; collisions with used blocks: {clash}")
    print("SELFTEST", "PASS" if not bad else f"FAIL ({bad})")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int)
    ap.add_argument("--k", type=int, default=32, help="repos per round")
    ap.add_argument("--min-mixed", type=int, default=0, help="oversampling: add 8-repo batches until this many mixed "
                    "(non-all-same) groups exist in the round")
    ap.add_argument("--max-extra", type=int, default=2, help="oversampling: at most this many extra batches")
    ap.add_argument("--model", default=None, help="request model name (live-LoRA path: policy-r<n>); default the "
                    "served base name")
    ap.add_argument("--check-stop", action="store_true")
    ap.add_argument("--keep-no-signal", action="store_true", help="export: include all-same groups at adv 0 (preflight)")
    ap.add_argument("--serve-op", choices=["load", "unload", "canary", "probe"])
    ap.add_argument("--lora-name")
    ap.add_argument("--lora-path")
    ap.add_argument("--differ-from", default="", help="canary: comma-separated tags that must differ (e.g. r0,r1)")
    ap.add_argument("--g", type=int, default=8, help="tries per repo (group size)")
    ap.add_argument("--trial", action="store_true", help="the paid trial: 2 repos (two_bugs, mod12), own seeds/run id")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="with --heldout: the second, never-seen 200-repo set")
    ap.add_argument("--tag", help="held-out policy tag: r0 = sft3, rN = policy after round N")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--key-file")
    ap.add_argument("--expect-root", help="directory the server must be serving (vLLM /models root)")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--no-record-logprobs", action="store_true",
                    help="do not ask vLLM for token ids / logprobs (recorded by default; held-out runs too)")
    ap.add_argument("--cap", type=float, default=500.0, help="list-price bookkeeping cap (real spend = GPU time)")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.heldout and a.report:
        heldout_report(RUN_FRESH if a.fresh else RUN_HELD)
        return
    if a.report:
        round_report(a.round, a.trial)
        return
    if a.export:
        export(a.round, a.trial, a.keep_no_signal)
        return
    if a.check_stop:
        sys.exit(0 if check_stop(a.round) else 3)
    if a.serve_op:
        key = open(a.key_file).readline().strip()
        model = a.model or td.MODEL
        if a.serve_op == "load":
            load_adapter(a.url, key, a.lora_name, a.lora_path)
        elif a.serve_op == "unload":
            unload_adapter(a.url, key, a.lora_name)
        elif a.serve_op == "canary":
            sys.exit(0 if canary(a.url, key, model, a.tag, [t for t in a.differ_from.split(",") if t]) else 4)
        else:
            sys.exit(0 if probe(a.url, key, model) else 5)
        return
    assert not a.fresh or a.heldout, "--fresh goes with --heldout"
    trace_dir = (TRACE_DIR_FRESH if a.fresh else TRACE_DIR_HELD) if a.heldout else (TRACE_DIR_TRIAL if a.trial else TRACE_DIR)
    sheet = hs.apply(SHEET_EVAL if a.heldout else SHEET_ROLLOUT, trace_dir=os.path.join(hs.ROOT, trace_dir))
    assert not os.environ.get("HALO_TRACE_TOOL"), "no trace tool on this track"
    hz = sheet["harness"]
    if a.heldout:
        assert a.tag, "--heldout needs --tag"
        js, run = ((heldout_jobs(a.tag, hz, SEED_FRESH0), RUN_FRESH) if a.fresh else (heldout_jobs(a.tag, hz), RUN_HELD))
    else:
        assert a.round, "--round N required"
        js = round_jobs(a.round, hz, k=2 if a.trial else a.k, g=a.g if not a.trial else min(a.g, 4), trial=a.trial)
        run = RUN_TRIAL if a.trial else RUN
    if a.dry:
        seeds = sorted({s for _, _, s in js})
        print(f"{run}: {len(js)} episodes on {len(seeds)} repos, seeds {seeds[0]}..{seeds[-1]}; "
              f"repos per kind {dict(Counter(sf.split('/')[2] for sf, _, s in {(sf.rsplit('/g', 1)[0], 0, s) for sf, _, s in js}))}")
        print("first 3:", [(sf, s) for sf, _, s in js[:3]], "| DB", hm.DB, "| traces", trace_dir)
        return
    if not a.run:
        ap.error("nothing to do: --run, --export, --report, --dry or --selftest")
    assert a.url and a.url.rstrip("/").endswith("/v1"), "--url must end in /v1"
    assert a.expect_root, "--expect-root is required: never sample from a server whose weights are unverified"
    key = open(a.key_file).readline().strip()
    os.makedirs(os.path.join(hs.ROOT, trace_dir), exist_ok=True)
    js = td.skip_done(js, run)
    if not js:
        print("[grpo] nothing to run: every episode already graded")
    else:
        check_root(a.url, key, a.expect_root)
        td.endpoint_check("grpo", a.url.rstrip("/"), sheet, key)
        record = not a.no_record_logprobs
        if record:
            install_logprob_recorder(sidecar_path(trace_dir))
        model = a.model or td.MODEL
        if model != td.MODEL:
            from cartographer.exec import pricing
            pricing.PRICES[model] = pricing.PRICES[td.MODEL]  # list-price bookkeeping only
        run_episodes(run, js, a.url.rstrip("/"), key, hz, a.cap, a.parallel, record, model)
        if not a.heldout and not a.trial and a.min_mixed:
            for b in range(a.max_extra):
                m = mixed_groups(a.round)
                print(f"[grpo] mixed groups after {b} extra batch(es): {m} (want >= {a.min_mixed})", flush=True)
                if m >= a.min_mixed:
                    break
                xj = td.skip_done(round_jobs(a.round, hz, g=a.g, extra_batch=b), run)
                run_episodes(run, xj, a.url.rstrip("/"), key, hz, a.cap, a.parallel, record, model)
    if a.heldout:
        heldout_report(run)
    else:
        round_report(a.round, a.trial)


if __name__ == "__main__":
    main()
