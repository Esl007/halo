"""One GRPO round on top of MERGED sft3, on one Modal H200. Deployed app; run_grpo.sh calls it through grpo_call.py
(spawn + get, so a dead local client never kills a round, and Modal's preemption restart re-runs the SAME input,
which is idempotent here).

Round n reads /vol/<root>/rollouts-r<n>.jsonl (halo_grpo.py --export: per episode the advantage, the chat messages,
and vLLM's own per-turn prompt/completion token ids + logprobs) and the policy that SAMPLED it: sft3 + adapter
r<n-1> (round 1: a fresh LoRA, B=0, so the policy is sft3 exactly). It writes adapter r<n> (+ optimizer state + stats)
and, on the merge path, /vol/<root>/merged-r<n> for the rollout server.

Defaults = the 2026-12-08 design decisions; every one is a flag:
  sequences   seq_source "tito": exact token sequences rebuilt from vLLM's ids (grpo_core.tito_segments); an episode
              without complete token ids is dropped (tito_fallback "drop") - or re-rendered through the TRAINING template
              ("render", train_qwen_lora.py's masks). More than max_missing_frac without ids -> SystemExit (blocker).
  loss        "dapo": token-level mean over the minibatch, clip-higher [1-0.2, 1+0.28], no KL (kl_coef 0), advantage as
              exported (r - leave-one-out mean, no std normalisation). "ppo": symmetric clip.
  old logp    recomputed HERE before any update (the PPO ratio's denominator); then truncated importance sampling
              against vLLM's sampled logprobs: w = min(exp(old - logp_vllm), tis_cap=2) per token (GDN decode in vLLM is
              recurrent, training is chunkwise - they never match exactly); plus a SEQUENCE mask: an episode whose
              mean |logp_vllm - old| > seq_mask_thresh gets no loss. old_logp "trainer" turns TIS off.
  steps       minibatches 4 -> 4 optimizer steps per round; lr 2e-5 constant (LoRA, short run); grad clip 1.0.
  LoRA        r32, alpha 64, dropout 0, EXPLICIT targets (attention + MLP + GDN in_proj_qkv/in_proj_z/out_proj; NOT
              in_proj_a/in_proj_b: unproven for vLLM LoRA serving, vLLM #47639 crashes on partial GDN packs).
Memory/speed: one segment at a time with grad accumulation; logits only at sampled positions, in checkpointed chunks;
gradient checkpointing (use_reentrant False), use_cache False; OOM on a segment -> retried at half length, then
skipped. GDN fast path (flash-linear-attention) asserted at load (require_fast). GDN decay params A_log kept in fp32
during training (cast back to bf16 before the merge).
Guards: DONE/MERGED_DONE markers (a finished round is never redone - preemption restarts return early), outputs
written to a .tmp dir -> commit -> rename -> marker -> commit; previous round's DONE required; attempts > 3 refuse;
non-finite loss -> that segment skipped; non-finite grad norm -> that step skipped; no step taken -> no adapter saved
(the last good one stays the policy) and SystemExit.

  modal deploy train_grpo.py
  python grpo_call.py train --round-n 1                    # spawn + wait + save stats (run_grpo.sh does this)
"""

import os
import sys

import modal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modal-serve"))  # deadman.py

APP_NAME = "qwen38-grpo-train"
VOL_NAME = "qwen38-weights"
SFT3_DIR = "/vol/qwen38-sft3"
TAGGED_TEMPLATE = "/vol/qwen38/chat_template.jinja.orig"  # the training template ({% generation %} tags)
TARGETS = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.57", "peft>=0.17", "accelerate", "flash-linear-attention", "ninja",
                 "packaging", "wheel")
    # causal-conv1d: prebuilt wheel if one matches torch/CUDA/python, else it would need nvcc (absent here) -> optional
    .run_commands("pip install --no-build-isolation causal-conv1d || echo 'causal-conv1d unavailable (torch conv fallback)'")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "DEADMAN_GRACE_S": os.environ.get("DEADMAN_GRACE_S", "900")})  # baked in at deploy / run
    .add_local_python_source("grpo_core", "deadman")
)


# Dead-man switch (deadman.py) + belt and braces: retries=0 (a preemption restart re-checks the heartbeat at start),
# hard timeout 2 h per call, short scaledown.
@app.function(image=image, volumes={"/vol": vol}, gpu="H200", timeout=2 * 3600, memory=131072, cpu=8,
              scaledown_window=60, retries=0)
def train_round(round_n: int, root: str = "grpo", lr: float = 2e-5, minibatches: int = 4,
                loss_type: str = "dapo", clip: float = 0.2, clip_high: float = 0.28, kl_coef: float = 0.0,
                old_logp: str = "vllm_tis", tis_cap: float = 2.0, seq_mask_thresh: float = 0.25,
                seq_source: str = "tito", tito_fallback: str = "drop", max_missing_frac: float = 0.2,
                max_len: int = 40960, lora_r: int = 32, targets: str = TARGETS, merge: bool = True,
                max_episodes: int = 0, keep_merged: int = 2, seed: int = 7, require_fast: bool = True,
                a_log_fp32: bool = True, measure_only: bool = False, deadman_grace_s: float = 0.0,
                max_wall_s: float = 0.0):
    import deadman
    # FIRST, before torch/weights: exit at once if the laptop heartbeat is missing/stale; watch it every 60 s
    deadman.start(f"trainer-r{round_n}", grace_s=deadman_grace_s or None, max_wall_s=max_wall_s or None)

    import json
    import math
    import os
    import random
    import shutil
    import time

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import grpo_core as gc

    t0 = time.time()

    def log(msg):
        print(f"[{int(time.time() - t0):5d}s] {msg}", flush=True)

    assert loss_type in ("dapo", "ppo") and old_logp in ("vllm_tis", "trainer")
    assert seq_source in ("tito", "render") and tito_fallback in ("drop", "render")
    base_dir = f"/vol/{root}"
    out_dir = f"{base_dir}/r{round_n}"
    prev_dir = f"{base_dir}/r{round_n - 1}" if round_n > 1 else None
    rollouts = f"{base_dir}/rollouts-r{round_n}.jsonl"
    merged_dir = f"{base_dir}/merged-r{round_n}"
    for i in range(10):  # reload fails with "volume busy" while any file is open; retry
        try:
            vol.reload()
            break
        except Exception as e:  # noqa: BLE001
            log(f"volume reload retry {i}: {e!r}")
            time.sleep(6)
    done = os.path.exists(f"{out_dir}/DONE")
    if not measure_only and done and (not merge or os.path.exists(f"{merged_dir}/MERGED_DONE")):
        log(f"{out_dir} already finished - returning its stats (preemption restart / duplicate call)")
        return json.load(open(f"{out_dir}/stats.json"))

    def do_merge(model):
        torch.cuda.empty_cache()
        model.eval()
        merged = model.merge_and_unload()
        mtmp = merged_dir + ".tmp"
        for pth in (mtmp, merged_dir):
            if os.path.exists(pth):
                shutil.rmtree(pth)
        merged.save_pretrained(mtmp, safe_serialization=True, max_shard_size="5GB")
        for f in os.listdir(SFT3_DIR):  # tokenizer + the STRIPPED serving template + side configs, never weights
            src = f"{SFT3_DIR}/{f}"
            if os.path.isfile(src) and not f.endswith((".safetensors", ".index.json")) and not os.path.exists(f"{mtmp}/{f}"):
                shutil.copyfile(src, f"{mtmp}/{f}")
        shutil.copyfile(f"{SFT3_DIR}/chat_template.jinja", f"{mtmp}/chat_template.jinja")
        assert "{% generation %}" not in open(f"{mtmp}/chat_template.jinja").read(), "tagged template leaked"
        vol.commit()
        os.rename(mtmp, merged_dir)
        open(f"{merged_dir}/MERGED_DONE", "w").write(str(int(time.time())))
        vol.commit()
        log(f"merged policy r{round_n} committed to {merged_dir}")
        old = f"{base_dir}/merged-r{round_n - keep_merged}"
        if keep_merged and round_n - keep_merged >= 1 and os.path.exists(old):
            shutil.rmtree(old)  # our own intermediate copy; adapter r<n-keep> stays and can be re-merged
            vol.commit()
            log(f"pruned {old} (adapter kept)")

    if not measure_only and done and merge:
        # adapter finished but the merge did not (crash/preemption mid-merge): merge THE SAVED adapter, never retrain
        log(f"{out_dir} has DONE but no MERGED_DONE - merging the saved adapter only")
        m = AutoModelForCausalLM.from_pretrained(SFT3_DIR, torch_dtype=torch.bfloat16, device_map={"": 0})
        do_merge(PeftModel.from_pretrained(m, out_dir))
        log("ALL DONE (merge-only resume)")
        return json.load(open(f"{out_dir}/stats.json"))
    if prev_dir and not os.path.exists(f"{prev_dir}/DONE"):
        raise SystemExit(f"previous round {prev_dir} has no DONE marker - refusing (rounds run in order)")
    if not os.path.exists(rollouts) and os.path.exists(rollouts + ".gz"):
        rollouts += ".gz"  # the laptop uploads the export gzipped (slow home uplink, 2026-12-08)
    if not os.path.exists(rollouts):
        raise SystemExit(f"{rollouts} missing - upload the round's export first")
    os.makedirs(base_dir, exist_ok=True)
    attempts_file = f"{base_dir}/r{round_n}.ATTEMPTS"
    attempts = (int(open(attempts_file).read().strip() or 0) if os.path.exists(attempts_file) else 0) + 1
    open(attempts_file, "w").write(str(attempts))
    vol.commit()
    log(f"round {round_n} attempt {attempts} (root {base_dir}); config: lr {lr} minibatches {minibatches} "
        f"loss {loss_type} clip [{clip},{clip_high if loss_type == 'dapo' else clip}] kl {kl_coef} old_logp {old_logp} "
        f"tis_cap {tis_cap} seq_mask {seq_mask_thresh} seq_source {seq_source} targets {targets}")
    if attempts > 3:
        raise SystemExit(f"attempt {attempts} > 3: crash/preemption loop - refusing to burn more GPU time")

    # ---------------- data -> segments ----------------
    tok = AutoTokenizer.from_pretrained(SFT3_DIR)
    tagged = open(TAGGED_TEMPLATE).read()
    import gzip
    eps = [json.loads(ln) for ln in (gzip.open(rollouts, "rt") if rollouts.endswith(".gz") else open(rollouts))
           if ln.strip()]
    if max_episodes:
        eps = eps[:max_episodes]
    data, cnt = [], {"tito": 0, "rendered": 0, "dropped_no_tokens": 0, "truncated_segments": 0, "no_mask": 0,
                     "multi_segment_episodes": 0}

    def render(e):
        enc = tok.apply_chat_template(e["messages"], tools=e.get("tools") or None, enable_thinking=False,
                                      chat_template=tagged, add_generation_prompt=False, return_dict=True,
                                      return_assistant_tokens_mask=True, tokenize=True)
        ids, mask = list(enc["input_ids"]), list(enc.get("assistant_masks") or [])
        pos = [t for t in range(1, min(len(ids), max_len)) if t < len(mask) and mask[t]]
        return [{"ids": ids[:max_len], "pos": pos, "vllm_lp": [float("nan")] * len(pos),
                 "truncated": len(ids) > max_len}] if pos else []

    for ei, e in enumerate(eps):
        segs = None
        if seq_source == "tito":
            turns = gc.reconstruct_turns(e.get("vllm_turns"))
            if turns:
                segs = gc.tito_segments(turns, max_len)
                cnt["tito"] += 1
            elif tito_fallback == "drop":
                cnt["dropped_no_tokens"] += 1
                continue
        if segs is None:
            segs = render(e)
            cnt["rendered"] += 1
        if not segs:
            cnt["no_mask"] += 1
            continue
        cnt["truncated_segments"] += sum(s["truncated"] for s in segs)
        cnt["multi_segment_episodes"] += int(len(segs) > 1)
        data.append({"ep": ei, "adv": float(e["adv"]), "kind": e["meta"]["kind"], "segs": segs})
    missing = cnt["dropped_no_tokens"] / max(len(eps), 1)
    log(f"rollouts: {len(eps)} read, {len(data)} usable; {cnt}; sampled tokens "
        f"{sum(len(s['pos']) for d in data for s in d['segs']):,} of {sum(len(s['ids']) for d in data for s in d['segs']):,}"
        f"; adv + {sum(d['adv'] > 0 for d in data)} / - {sum(d['adv'] < 0 for d in data)}")
    if seq_source == "tito" and missing > max_missing_frac:
        raise SystemExit(f"BLOCKER: {missing:.0%} of episodes have no complete vLLM token ids (> {max_missing_frac:.0%}) - "
                         f"token-in/token-out is not available from this server; see FINDINGS before switching to 'render'")
    if not data:
        raise SystemExit("no usable episodes")
    s0 = data[0]["segs"][0]
    log(f"sanity: first sampled tokens decode to {tok.decode([s0['ids'][p] for p in s0['pos']][:80])[:240]!r}")

    import logging
    fallback_msgs = []

    class _Catch(logging.Handler):
        def emit(self, rec):
            m = rec.getMessage()
            if "falling back" in m or "much slower" in m:
                fallback_msgs.append(m[:200])
    logging.getLogger("transformers").addHandler(_Catch())
    # ---------------- model ----------------
    model = AutoModelForCausalLM.from_pretrained(SFT3_DIR, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    fp = gc.fast_path_status(model)
    log(f"GDN path: {fp}")
    if require_fast and not fp["delta_rule_fast"]:
        raise SystemExit("GDN fast path NOT active (flash-linear-attention not bound) - the slow torch path would be "
                         "both slow and a different numeric path; fix the image or pass --no-require-fast knowingly")
    if a_log_fp32:
        n = 0
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.data = p.data.float()
                n += 1
        log(f"A_log kept in fp32 ({n} tensors)")
    if prev_dir:
        model = PeftModel.from_pretrained(model, prev_dir, is_trainable=True)
        log(f"policy = sft3 + {prev_dir}")
    else:
        tm = targets if targets == "all-linear" else [t.strip() for t in targets.split(",")]
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                                                 target_modules=tm, task_type="CAUSAL_LM"))
        log(f"fresh LoRA r{lora_r} on {tm} (B=0): round-1 policy == sft3")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    logps, decoder, lm_head, dev = gc.make_logp_fn(model)
    log(f"model ready; VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    model.eval()
    gap = gc.selfcheck(model, logps, s0["ids"], s0["pos"])
    log(f"self-check decoder+lm_head vs model logits: max |dlogp| = {gap:.2e}")
    if not gap < 5e-2:
        raise SystemExit(f"SELF-CHECK FAILED ({gap}) - the chunked log-prob path does not match the model")

    # ---------------- old log-probs, entropy, mismatch vs vLLM, TIS weights, sequence mask ----------------
    diffs, ents, n_tis_trunc, n_tis_tok, masked_eps = [], [], 0, 0, 0
    with torch.no_grad():
        for i, d in enumerate(data):
            ep_diffs = []
            for s in d["segs"]:
                old, ent = logps(s["ids"], s["pos"], grad=False, with_entropy=True)
                s["old"] = old.detach()
                ents.append(ent.float().cpu())
                if kl_coef > 0:
                    with model.disable_adapter():
                        s["ref"] = logps(s["ids"], s["pos"], grad=False)[0].detach()
                vl = torch.tensor(s["vllm_lp"], device=dev, dtype=torch.float32)
                have = ~torch.isnan(vl)
                if have.any():
                    ad = (old[have] - vl[have]).abs()
                    ep_diffs.append(ad.cpu())
                if old_logp == "vllm_tis":
                    raw = torch.exp(old - torch.where(have, vl, old))
                    s["tis"] = torch.clamp(raw, max=tis_cap)
                    n_tis_trunc += int((raw > tis_cap).sum().item())
                    n_tis_tok += int(have.sum().item())
            if ep_diffs:
                ed = torch.cat(ep_diffs)
                diffs.append(ed)
                d["mismatch"] = ed.mean().item()
                if seq_mask_thresh and d["mismatch"] > seq_mask_thresh:
                    d["masked"] = True
                    masked_eps += 1
            if (i + 1) % 25 == 0:
                log(f"old log-probs {i + 1}/{len(data)}")
    alld = torch.cat(diffs) if diffs else torch.zeros(1)
    alle = torch.cat(ents) if ents else torch.zeros(1)
    mm = {"mean_abs_logp_diff": alld.mean().item(), "max_abs_logp_diff": alld.max().item(),
          "p99_abs_logp_diff": alld.quantile(0.99).item() if alld.numel() > 1 else alld.max().item(),
          "tis_truncated_frac": n_tis_trunc / max(n_tis_tok, 1), "tokens_with_vllm_lp": int(alld.numel()) if diffs else 0,
          "seq_masked_episodes": masked_eps, "mean_entropy": alle.mean().item(),
          "mean_old_logp": torch.cat([s["old"] for d in data for s in d["segs"]]).float().mean().item()}
    log(f"mismatch/entropy: {mm}")
    stats = {"round": round_n, "episodes": len(data), "counts": cnt, **mm, "lr": lr, "loss_type": loss_type,
             "clip": [clip, clip_high if loss_type == "dapo" else clip], "kl_coef": kl_coef, "old_logp": old_logp,
             "tis_cap": tis_cap, "seq_mask_thresh": seq_mask_thresh, "targets": targets, "gdn_path": fp,
             "steps": []}
    if measure_only:  # timing: full forward+backward over EVERY segment, twice (pass 1 = warm-up/kernel compile)
        segs_all = [s for d in data for s in d["segs"]]
        tot_ids = sum(len(s["ids"]) for s in segs_all)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        passes = []
        for pi in range(2):
            torch.cuda.synchronize()
            tp = time.time()
            for s in segs_all:
                new, _ = logps(s["ids"], s["pos"], grad=True)
                (-(new.sum()) / len(s["pos"])).backward()
            torch.cuda.synchronize()
            model.zero_grad(set_to_none=True)
            dt = time.time() - tp
            passes.append(round(dt, 1))
            log(f"TIMING fwd+bwd pass {pi + 1}: {tot_ids:,} tokens in {dt:.1f} s = {tot_ids / dt:,.0f} tok/s")
        model.eval()
        torch.cuda.synchronize()
        tp = time.time()
        with torch.no_grad():
            for s in segs_all:
                logps(s["ids"], s["pos"], grad=False, with_entropy=True)
        torch.cuda.synchronize()
        dt_ng = time.time() - tp
        log(f"TIMING no-grad old-logprob pass: {tot_ids:,} tokens in {dt_ng:.1f} s = {tot_ids / dt_ng:,.0f} tok/s")
        stats["measure"] = {"tokens": tot_ids, "segments": len(segs_all), "fwd_bwd_pass_s": passes,
                            "fwd_bwd_tok_s": round(tot_ids / passes[-1]), "nograd_s": round(dt_ng, 1),
                            "nograd_tok_s": round(tot_ids / dt_ng),
                            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9, "wall_s": int(time.time() - t0),
                            "fallback_warnings": fallback_msgs}
        log(f"MEASURE ONLY: {stats['measure']}")
        return stats

    # ---------------- DAPO / PPO-clip steps ----------------
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    if prev_dir and os.path.exists(f"{prev_dir}/optim.pt"):
        opt.load_state_dict(torch.load(f"{prev_dir}/optim.pt", map_location=dev))
        for g in opt.param_groups:
            g["lr"] = lr
        log("optimizer state carried over from the previous round")
    model.train()
    hi = 1 + (clip_high if loss_type == "dapo" else clip)
    lo = 1 - clip
    active = [i for i, d in enumerate(data) if not d.get("masked")]
    rnd = random.Random(seed * 1000 + round_n)
    rnd.shuffle(active)
    splits = [active[i::minibatches] for i in range(minibatches)]
    steps_taken, oom_halved, oom_skipped, nan_skipped = 0, 0, 0, 0
    for si, idx in enumerate(splits):
        n_tok = sum(len(s["pos"]) for i in idx for s in data[i]["segs"])
        if not n_tok:
            continue
        tot_loss, clipped, ratio_sum = 0.0, 0, 0.0
        opt.zero_grad(set_to_none=True)
        for j, i in enumerate(idx):
            d = data[i]
            a = torch.tensor(d["adv"], device=dev)
            for s in d["segs"]:
                ids, pos, k = s["ids"], s["pos"], len(s["pos"])
                for attempt in range(3):
                    try:
                        new, _ = logps(ids, pos, grad=True)
                        ratio = torch.exp(new - s["old"][:k])
                        per_tok = -torch.min(ratio * a, torch.clamp(ratio, lo, hi) * a)
                        if "tis" in s:
                            per_tok = per_tok * s["tis"][:k]
                        if kl_coef > 0:
                            x = s["ref"][:k] - new
                            per_tok = per_tok + kl_coef * (torch.exp(x) - x - 1)
                        loss = per_tok.sum() / n_tok
                        if not torch.isfinite(loss):
                            nan_skipped += 1
                            break
                        loss.backward()
                        tot_loss += loss.item()
                        clipped += int(((ratio < lo) | (ratio > hi)).sum().item())
                        ratio_sum += ratio.detach().sum().item()
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if attempt == 2:
                            oom_skipped += 1
                            log(f"OOM: segment of episode {d['ep']} skipped after 2 halvings")
                            break
                        cut = len(ids) // 2
                        k = sum(1 for p in pos if p < cut)
                        ids, pos = ids[:cut], pos[:k]
                        oom_halved += 1
                        log(f"OOM: retrying episode {d['ep']} segment at {cut} tokens")
                        if not k:
                            break
            if (j + 1) % 20 == 0:
                log(f"step {si + 1}/{minibatches}: {j + 1}/{len(idx)} episodes; "
                    f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        st = {"step": si + 1, "episodes": len(idx), "tokens": n_tok, "loss": tot_loss, "grad_norm": gnorm,
              "clip_frac": clipped / max(n_tok, 1), "mean_ratio": ratio_sum / max(n_tok, 1)}
        if not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            st["skipped"] = "non-finite grad norm"
            log(f"step {si + 1} SKIPPED: non-finite grad norm")
        else:
            opt.step()
            steps_taken += 1
        stats["steps"].append(st)
        log(f"optimizer step {si + 1}: {st}")
    stats.update({"steps_taken": steps_taken, "oom_halved": oom_halved, "oom_skipped": oom_skipped,
                  "nan_segments_skipped": nan_skipped,
                  "max_grad_norm": max((s["grad_norm"] for s in stats["steps"] if math.isfinite(s["grad_norm"])), default=0),
                  "clip_frac": (sum(s["clip_frac"] * s["tokens"] for s in stats["steps"])
                                / max(sum(s["tokens"] for s in stats["steps"]), 1)),
                  "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9, "train_wall_s": int(time.time() - t0)})
    if not steps_taken:
        raise SystemExit("no optimizer step taken - NOT saving; the previous adapter stays the policy")

    # ---------------- save: tmp -> commit -> rename -> marker -> commit ----------------
    if a_log_fp32:
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.data = p.data.to(torch.bfloat16)
    tmp = out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    torch.save(opt.state_dict(), f"{tmp}/optim.pt")
    json.dump(stats, open(f"{tmp}/stats.json", "w"), indent=1)
    vol.commit()
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)  # a DONE-less leftover from a crashed attempt
    os.rename(tmp, out_dir)
    open(f"{out_dir}/DONE", "w").write(str(int(time.time())))
    vol.commit()
    log(f"adapter + optimizer + stats committed to {out_dir}")
    if merge:
        del opt
        do_merge(model)
    log("ALL DONE")
    return stats
