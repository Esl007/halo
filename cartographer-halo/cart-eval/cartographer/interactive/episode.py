"""One interactive episode: the model acts through native function calling,
each call is executed in `InteractiveEnv`, and the result (or error) is fed
back as a `tool` message before the model's next turn.

`protocol="text_fallback"` additionally accepts calls written as text (see
`textcalls.py`) on turns with no native call, feeding results back as a user
message. Native stays the default so earlier results keep their meaning;
every episode records which protocol it actually used."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable

from .env import InteractiveEnv
from .textcalls import catalog_prompt, format_tool_results, parse_text_tool_calls

# Outcomes that say something about the MODEL (graded PASS/FAIL) vs. about the
# measurement (graded ERROR, excluded from rates like every other province).
MODEL_OUTCOMES = ("goal_reached", "stopped_short", "budget_exhausted", "turn_limit", "context_exhausted")
INFRA_OUTCOMES = ("api_error", "cap_hit", "cost_capped")

# The episode protocol's version, stamped on every record (`protocol_version=` in
# verifier_detail, `protocol_version` in realized_dims). Records written before the
# stamp existed are v1. Compare episode-level results across versions only with care.
#   v1 (until 2026-10-09): text-protocol calls read only by the line regex (a call whose
#      arguments span lines was not seen); tool results fed back as JSON.
#   v2: a fenced block made only of call statements is read with `ast` first (multi-line
#      calls parse; single-line calls parse exactly as in v1); tool results are rendered
#      as text when the environment defines `render_result` (Province VI's RepoEnv only),
#      otherwise JSON as before -- `result_rendering` records which.
PROTOCOL_VERSION = 2
#   v3 (opt-in, `run_episode(turn_discipline=True)`; docs/spec-iii-protocol-v3-and-belief-power.md):
#      Province VI's turn discipline for ANY text-protocol environment -- generation stops where a
#      second call or a self-written tool_output begins, one call executes per turn, and a capped turn
#      whose first call block was complete executes that call. v2 and v3 records are NEVER pooled.
PROTOCOL_VERSION_V3 = 3
V3_TEXT_STOP = ("```tool_output", "\nthought\n```", "```\n```tool_code", "```\n\n```tool_code")

# Context-window guard (only when `run_episode(context_window=...)` is given, e.g. a
# self-hosted vLLM endpoint whose --max-model-len rejects prompt + max_tokens beyond it
# with a 400). The prompt size is ESTIMATED from characters (3 per token: conservative
# for code and English), so a turn's max_tokens is clamped to what fits; when less than
# `MIN_TURN_TOKENS` would fit, the episode ends as `context_exhausted` (a model outcome:
# the end state is judged, like `budget_exhausted`).
CHARS_PER_TOKEN = 3.0
CONTEXT_MARGIN = 512
MIN_TURN_TOKENS = 1536


def _written_calls(text: str, param_orders) -> list:
    """Every call a message wrote, closed fences or not (the measure, not what was executed)."""
    t = text if text.count("```") % 2 == 0 else text + "\n```"
    return parse_text_tool_calls(t, param_orders)


_COMPLETE_BLOCK = None


def _first_complete_call(text: str) -> str | None:
    """`text` up to the end of its first complete fenced block that parses as
    at least one call, or None."""
    import re

    global _COMPLETE_BLOCK
    if _COMPLETE_BLOCK is None:
        _COMPLETE_BLOCK = re.compile(r"```[ \t]*[A-Za-z_]*[ \t]*\n.*?```", re.DOTALL)
    for m in _COMPLETE_BLOCK.finditer(text):
        head = text[:m.end()]
        if parse_text_tool_calls(m.group(0), {}):
            return head
    return None


def estimate_tokens(messages: list[dict], tools: list | None = None) -> int:
    chars = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / CHARS_PER_TOKEN) + 8 * len(messages)


def protocol_version_of(record) -> int:
    """The episode protocol version a record was measured under (1 if unstamped)."""
    for part in (record.verifier_detail or "").split(";"):
        if part.startswith("protocol_version="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                break
    v = (record.realized_dims or {}).get("protocol_version")
    return int(v) if v else 1


@dataclass
class EpisodeResult:
    outcome: str
    summary: dict
    turns: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    error: str | None = None
    finish_reason: str | None = None
    protocol: str = "none"  # native | text | mixed | none (no call ever made)
    protocol_version: int = PROTOCOL_VERSION
    result_rendering: str = "json"  # json | text (the environment's own render_result)
    skipped_calls: int = 0  # calls beyond the environment's max_calls_per_turn (not executed)
    truncated_turns: int = 0  # capped turns accepted because their call was complete (env opt-in)
    calls_written_first_turn: int = 0  # how many calls the FIRST message wrote (blind-trajectory measure)
    assistant_texts: tuple = ()  # each turn's text (clipped to `keep_texts` head + tail), when asked for
    # halo eval copy (2026-12-04, the "recorder"): the full conversation as sent to the model, and one raw
    # entry per assistant turn (unclipped text, reasoning even when it is not sent back, tool calls, finish
    # reason, tokens). `msg_index` is where that turn's assistant message sits in `messages` (if appended).
    messages: tuple = ()
    turn_log: tuple = ()


def run_episode(
    client,
    model: str,
    env: InteractiveEnv,
    max_tokens: int = 16000,
    temperature: float = 0.0,
    cost_fn: Callable[[str, int, int], float] | None = None,
    may_continue: Callable[[float], bool] | None = None,
    retry_max_tokens: int | None = 32000,
    protocol: str = "native",
    context_window: int | None = None,
    keep_texts: int = 0,
    turn_discipline: bool = False,
) -> EpisodeResult:
    """Run until the goal is reached, the model stops calling tools, the
    call budget is spent, or an infrastructure problem ends the episode.
    `may_continue(cost_so_far)` is checked before every turn so a campaign's
    cost cap binds mid-episode, not only between episodes. A turn truncated
    at `max_tokens` is re-issued once at `retry_max_tokens` (the single-shot
    evaluators' 16000/32000 policy) before the episode is called `cap_hit`."""
    if protocol not in ("native", "text_fallback"):
        raise ValueError(f"unknown protocol {protocol!r}")
    messages = env.opening_messages()
    tools = env.tools_schema()
    param_orders = {t["function"]["name"]: list(t["function"]["parameters"]["properties"]) for t in tools}
    if protocol == "text_fallback":
        # some providers drop `tools` for some models; put the catalog in the prompt too
        messages[0] = {**messages[0], "content": messages[0]["content"] + catalog_prompt(tools)}
    # In text_fallback the request must not carry `tools` at all: a server
    # with no tool-call parser for the model 400s the whole request (the
    # self-hosted vLLM Gemma 4 endpoint did exactly this on 2026-10-03,
    # turning every episode into api_error/protocol=none). Nebius merely
    # dropped the field, which is why the Gemma 3 runs never hit it.
    request_tools = None if protocol == "text_fallback" else tools
    # an environment may render its own results as text (Province VI's file contents); default JSON
    render = getattr(env, "render_result", None)
    # environment opt-ins (Province VI): stop sequences for the text protocol, calls per turn
    stop = list(getattr(env, "text_stop", ()) or ()) if protocol == "text_fallback" else []
    per_turn = getattr(env, "max_calls_per_turn", None)
    accept_capped = bool(getattr(env, "accept_capped_complete_call", False))
    if turn_discipline:  # protocol v3: the environment's own opt-ins, or VI's defaults
        stop = (stop or list(V3_TEXT_STOP)) if protocol == "text_fallback" else []
        per_turn = per_turn or 1
        accept_capped = True
    first_turn_calls = None  # calls WRITTEN in the first assistant message (before any per-turn cut)
    truncated = 0
    skipped = 0
    texts: list[str] = []
    turn_log: list[dict] = []
    used: set[str] = set()
    t_in = t_out = 0
    cost = latency = 0.0
    outcome, error, finish = "turn_limit", None, None
    turns = 0
    for _ in range(env.call_budget + 4):
        if may_continue is not None and not may_continue(cost):
            outcome = "cost_capped"
            break
        caps = [max_tokens]
        if retry_max_tokens and retry_max_tokens > max_tokens:
            caps.append(retry_max_tokens)
        if context_window:
            room = context_window - estimate_tokens(messages, request_tools) - CONTEXT_MARGIN
            if room < MIN_TURN_TOKENS:
                outcome = "context_exhausted"
                break
            caps = list(dict.fromkeys(min(c, room) for c in caps))
        for cap in caps:
            r = (client.chat_turn(model, messages, request_tools, max_tokens=cap, temperature=temperature, stop=stop)
                 if stop else
                 client.chat_turn(model, messages, request_tools, max_tokens=cap, temperature=temperature))
            t_in += r.tokens_in
            t_out += r.tokens_out
            latency += r.latency_ms
            if cost_fn is not None:
                cost += cost_fn(model, r.tokens_in, r.tokens_out)
            if r.error is not None or r.finish_reason != "length":
                break
            if may_continue is not None and not may_continue(cost):
                break
        turns += 1
        finish = r.finish_reason
        turn_log.append({"turn": turns, "msg_index": len(messages), "finish_reason": r.finish_reason,
                         "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "error": r.error,
                         "text": r.text or "", "reasoning": getattr(r, "reasoning", None) or "",
                         "tool_calls": (r.message or {}).get("tool_calls") or []})
        if keep_texts:
            t = r.text or ""
            texts.append(t if len(t) <= 2 * keep_texts else t[:keep_texts] + f"\n...[{len(t) - 2 * keep_texts} chars clipped]...\n" + t[-keep_texts:])
        if r.error is not None:
            outcome, error = "api_error", r.error
            break
        truncated_reply = None
        if r.finish_reason == "length":
            # An environment may accept a capped TEXT turn whose action was already complete:
            # the first complete call block was emitted before the cap, and only what came after
            # it was cut (Province VI: Gemma 4 QAT hand-traces code after its call). The kept
            # message ends at that block, like a native call ends its message. No complete call
            # -> `cap_hit` (ERROR) as before.
            head = _first_complete_call(r.text or "") if (accept_capped and protocol == "text_fallback"
                                                          and not r.tool_calls) else None
            if head is None and os.environ.get("HALO_TRUNC_CONTINUE") == "1" and not r.tool_calls:
                # halo eval copy (2026-12-04, reviewer-agreed): a turn cut at the length cap is a server
                # limit, not a task failure. Tell the model and continue; the verifier grades the end
                # state. After 4 cut turns the episode ends as `truncation_limit` (graded, not ERROR).
                truncated += 1
                if truncated > 4:
                    outcome = "truncation_limit"
                    break
                messages.append({"role": "assistant", "content": r.text or ""})
                messages.append({"role": "user", "content": "Your previous reply was cut off at the length limit "
                                 "before you made a tool call. Continue by making a tool call."})
                continue
            if head is None:
                outcome = "cap_hit"
                break
            truncated += 1
            truncated_reply = head
        if not r.tool_calls:
            reply = truncated_reply if truncated_reply is not None else (r.text or "")
            if stop and truncated_reply is None and reply.count("```") % 2 == 1:
                reply += "\n```"  # a stop string cut the closing fence of the last block
            text_calls = parse_text_tool_calls(reply, param_orders) if protocol == "text_fallback" else []
            if first_turn_calls is None:
                first_turn_calls = len(_written_calls(r.text or "", param_orders)) if protocol == "text_fallback" \
                    else 0
            if not text_calls:
                outcome = "goal_reached" if env.goal_reached else "stopped_short"
                break
            used.add("text")
            messages.append({"role": "assistant", "content": reply})
            results = []
            if per_turn and len(text_calls) > per_turn:
                skipped += len(text_calls) - per_turn
                text_calls = text_calls[:per_turn]
                results_note = (f"(only the first {per_turn} call of your message was executed: one call per "
                                "turn; read its result, then send the next call)")
            else:
                results_note = None
            for name, args in text_calls:
                if env.calls_left <= 0:
                    results.append((name, {"status": "error", "error": "call budget exhausted"}))
                    continue
                results.append((name, env.step(name, args if isinstance(args, dict) else {})))
                if env.goal_reached:
                    break
            messages.append({"role": "user", "content": format_tool_results(results, render)
                             + (f"\n{results_note}" if results_note else "")})
            if env.goal_reached:
                outcome = "goal_reached"
                break
            if env.calls_left <= 0:
                outcome = "budget_exhausted"
                break
            continue
        if first_turn_calls is None:
            first_turn_calls = len(r.tool_calls)
        used.add("native")
        _am = {"role": "assistant", "content": r.text or "", "tool_calls": r.message.get("tool_calls")}
        # halo eval copy: HALO_KEEP_REASONING=1 sends the turn's reasoning back as `reasoning_content`
        # (Qwen3.8's template preserves thinking across turns; Nebius renders the field, verified
        # 2026-12-03: 97 -> 136 prompt tokens). Off by default so earlier runs stay reproducible.
        if os.environ.get("HALO_KEEP_REASONING") == "1" and getattr(r, "reasoning", None):
            _am["reasoning_content"] = r.reasoning
        messages.append(_am)
        for i_call, (call_id, name, arg_json) in enumerate(r.tool_calls):
            if per_turn and i_call >= per_turn:
                skipped += 1
                messages.append({"role": "tool", "tool_call_id": call_id, "content":
                                 "not executed: one tool call per turn; send it again after reading the result"})
                continue
            if env.calls_left <= 0:
                result = {"status": "error", "error": "call budget exhausted"}
            else:
                try:
                    args = json.loads(arg_json) if arg_json else {}
                except ValueError:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                result = env.step(name, args)
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": render(result) if render is not None else json.dumps(result)})
        if env.goal_reached:
            outcome = "goal_reached"
            break
        if env.calls_left <= 0:
            outcome = "budget_exhausted"
            break
    return EpisodeResult(
        outcome=outcome,
        summary=env.summary(),
        turns=turns,
        tokens_in=t_in,
        tokens_out=t_out,
        cost_usd=cost,
        latency_ms=latency,
        error=error,
        finish_reason=finish,
        protocol="mixed" if len(used) > 1 else (next(iter(used)) if used else "none"),
        protocol_version=PROTOCOL_VERSION_V3 if turn_discipline else PROTOCOL_VERSION,
        result_rendering="text" if render is not None else "json",
        calls_written_first_turn=first_turn_calls or 0,
        skipped_calls=skipped,
        truncated_turns=truncated,
        assistant_texts=tuple(texts),
        messages=tuple(messages),
        turn_log=tuple(turn_log),
    )
