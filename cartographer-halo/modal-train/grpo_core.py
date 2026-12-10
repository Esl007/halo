"""GRPO core shared by train_grpo.py (Modal trainer) and modal-serve/grpo_preflight.py. No Modal imports here.

Pure-python part (testable offline, no torch): rebuilding each episode's exact token sequences from what vLLM
returned (token-in/token-out), and the per-token importance weights. Torch part (imported lazily): chunked
log-probs over sampled tokens only, entropy, GDN fast-path check.

Token-in/token-out (design 2026-12-08): halo_grpo.py records, per assistant turn, the prompt token ids as a delta
(lcp vs the previous turn's prompt+completion, delta = prompt[lcp:]), the completion token ids and their logprobs.
reconstruct_turns() turns that back into exact (prompt_ids, completion_ids, logprobs) per turn. tito_segments()
concatenates turns into as few EXACT sequences as possible: a turn whose prompt starts with the running sequence
extends it (prompt suffix = tool results + the next generation prompt, never trained on); a turn whose prompt does
not (the server's chat-template re-render of an earlier turn changed tokens) starts a new segment with its full
prompt. Every sampled token is therefore scored in exactly the context vLLM sampled it in. Only sampled completion
tokens are trained on.
"""

from __future__ import annotations

import math

NAN = float("nan")


def reconstruct_turns(vturns):
    """vllm_turns (from rollouts-r<n>.jsonl) -> [(prompt_ids, completion_ids, logprobs)] or None if anything is missing
    or inconsistent (then the episode cannot be trained token-in/token-out)."""
    if not vturns:
        return None
    prev, out = [], []
    for t in sorted(vturns, key=lambda x: x.get("turn", 0)):
        if t.get("prompt_ids_missing") or t.get("delta") is None or not t.get("token_ids"):
            return None
        if t.get("prev_len") != len(prev) or t.get("lcp", -1) > len(prev):
            return None  # recorder state and our replay disagree: refuse rather than guess
        prompt = prev[:t["lcp"]] + list(t["delta"])
        comp = list(t["token_ids"])
        lps = list(t.get("logprobs") or [])
        out.append((prompt, comp, lps))
        prev = prompt + comp
    return out


def tito_segments(turns, max_len):
    """[(prompt, completion, logprobs)] -> [{"ids", "pos", "vllm_lp"}]; pos = positions of sampled tokens (each >= 1),
    vllm_lp aligned with pos (NaN where vLLM gave no logprob). Tokens at or beyond max_len are dropped (head kept)."""
    segs, cur = [], None
    for prompt, comp, lps in turns:
        if cur is not None and len(prompt) >= len(cur["ids"]) and prompt[:len(cur["ids"])] == cur["ids"]:
            cur["ids"].extend(prompt[len(cur["ids"]):])
        else:
            cur = {"ids": list(prompt), "pos": [], "vllm_lp": []}
            segs.append(cur)
        start = len(cur["ids"])
        cur["ids"].extend(comp)
        cur["pos"].extend(range(start, start + len(comp)))
        cur["vllm_lp"].extend([(NAN if lp is None else float(lp)) for lp in lps[:len(comp)]]
                              + [NAN] * max(0, len(comp) - len(lps)))
    out = []
    for s in segs:
        keep = [k for k, p in enumerate(s["pos"]) if p < max_len]
        if keep and s["pos"][0] >= 1:
            out.append({"ids": s["ids"][:max_len], "pos": [s["pos"][k] for k in keep],
                        "vllm_lp": [s["vllm_lp"][k] for k in keep], "truncated": len(keep) < len(s["pos"])})
    return out


def tis_weights(old, vllm_lp, cap):
    """Per-token truncated importance weight min(exp(old - vllm), cap); 1.0 where vLLM gave no logprob.
    Returns (weights, n_truncated, abs_diffs) - pure python version for tests; the trainer uses the torch twin."""
    w, n_trunc, diffs = [], 0, []
    for o, v in zip(old, vllm_lp):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            w.append(1.0)
            continue
        diffs.append(abs(o - v))
        x = math.exp(o - v)
        if x > cap:
            n_trunc += 1
            x = cap
        w.append(x)
    return w, n_trunc, diffs


# ---------------- torch part ----------------
def _bound_impl(fn, depth=0, seen=None):
    """transformers >= 5.x binds the GDN kernels at DECORATION time (integrations/hub_kernels.py
    use_kernel_func_from_hub_with_fallback): the module attribute is a wrapper whose closure holds `implementation`
    (the fla / causal_conv1d function, or the torch reference). Walk closures + __wrapped__ and return the
    __module__ of the first non-transformers callable found, else 'torch-reference'."""
    seen = seen if seen is not None else set()
    if fn is None or id(fn) in seen or depth > 6:
        return None
    seen.add(id(fn))
    mod = getattr(fn, "__module__", "") or ""
    if callable(fn) and depth > 0 and not mod.startswith("transformers") and mod not in ("functools", "builtins"):
        return mod
    kids = [getattr(fn, "__wrapped__", None)]
    for c in (getattr(fn, "__closure__", None) or ()):
        try:
            kids.append(c.cell_contents)
        except ValueError:
            pass
    for k in kids:
        if callable(k):
            r = _bound_impl(k, depth + 1, seen)
            if r:
                return r
    return None


def fast_path_status(base_model):
    """Which GDN path the HF model will use. Reads the implementation each kernel wrapper actually bound
    (transformers 5.x), falling back to the old module-level names (transformers 4.x)."""
    import sys
    mod = sys.modules.get(type(base_model).__module__)
    st = {"module": getattr(mod, "__name__", "?")}
    for name in ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
                 "causal_conv1d_fn", "causal_conv1d_update"):
        f = getattr(mod, name, None) if mod is not None else None
        if f is not None:
            st[name] = _bound_impl(f) or "torch-reference"
    for pkg in ("fla", "causal_conv1d", "kernels"):
        try:
            __import__(pkg)
            st[f"{pkg}_import"] = True
        except Exception as e:  # noqa: BLE001
            st[f"{pkg}_import"] = f"no: {e!r}"[:120]
    dr = st.get("torch_chunk_gated_delta_rule") or st.get("chunk_gated_delta_rule") or ""
    # 4.x: the module imported fla's chunk_gated_delta_rule directly -> its __module__ is fla's
    st["delta_rule_fast"] = dr.startswith("fla") or (dr not in ("", "torch-reference") and "fla" in dr)
    return st


def make_logp_fn(model):
    """Returns logps(ids, pos, grad, with_entropy) -> (logp[pos], entropy[pos] or None), computing logits ONLY at the
    sampled positions, in checkpointed 2048-token chunks from the decoder's last hidden state."""
    import torch
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = base.get_decoder() if hasattr(base, "get_decoder") else base.model
    lm_head = base.get_output_embeddings()
    dev = next(model.parameters()).device

    def chunk(h, tgt):
        lp = torch.log_softmax(lm_head(h).float(), dim=-1)
        return lp.gather(-1, tgt[:, None])[:, 0]

    def chunk_ent(h, tgt):
        lp = torch.log_softmax(lm_head(h).float(), dim=-1)
        return lp.gather(-1, tgt[:, None])[:, 0], -(lp.exp() * lp).sum(-1)

    def logps(ids, pos, grad, with_entropy=False):
        x = torch.tensor([ids], device=dev)
        hidden = decoder(input_ids=x, use_cache=False).last_hidden_state[0]
        p = torch.tensor(pos, device=dev)
        h, tgt = hidden[p - 1], x[0, p]
        outs, ents = [], []
        for i in range(0, len(pos), 2048):
            if grad:
                outs.append(checkpoint(chunk, h[i:i + 2048], tgt[i:i + 2048], use_reentrant=False))
            elif with_entropy:
                a, e = chunk_ent(h[i:i + 2048], tgt[i:i + 2048])
                outs.append(a)
                ents.append(e)
            else:
                outs.append(chunk(h[i:i + 2048], tgt[i:i + 2048]))
        return torch.cat(outs), (torch.cat(ents) if ents else None)

    return logps, decoder, lm_head, dev


def selfcheck(model, logps, ids, pos):
    """decoder + lm_head must reproduce the model's own logits (final norm, no missed softcap). Returns max |dlogp|."""
    import torch
    with torch.no_grad():
        ids, pos = ids[:256], [p for p in pos if p < 256] or [255]
        x = torch.tensor([ids], device=next(model.parameters()).device)
        full = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
        p = torch.tensor(pos, device=x.device)
        ref = full[p - 1].gather(-1, x[0, p][:, None])[:, 0]
        mine, _ = logps(ids, pos, grad=False)
        return (ref - mine).abs().max().item()
