"""Pre-flight check: prove the program does what the settings sheet says BEFORE any paid run.

  python scripts/preflight.py --settings settings/qwen-think-on.json [--settings settings/qwen-think-off.json]
  python scripts/preflight.py --settings ... --offline      # free checks only (no API call, no stamp)

Checks, per sheet:
  1. sheet   every setting has a written source; no old switches left in the environment
  2. code    the program's fixed values match the sheet (read timeout, model name)
  3. live    1-2 tiny real calls (a few cents): the API accepts every request setting, the request actually
             sent carries exactly the sheet's values, reasoning is present/absent as the sheet expects, and
             (thinking on) sending reasoning back is accepted
  4. record  a scripted attempt through the real evaluator with a fake model (free): the saved trace holds
             the full conversation, unclipped reasoning, the tool results, verdict, diff and the sheet hash;
             and the budget guard refuses an attempt whose worst case would pass the total cap
A pass writes results/preflight/<sheet+code hash>.json; paid runs refuse to start without it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import halo_settings as hs  # noqa: E402


def check_code(sheet, fail, obs):
    from cartographer.exec import client as cm
    import halo_map as hm
    if float(cm.DEFAULT_READ_TIMEOUT_S) != float(sheet["harness"]["read_timeout_s"]):
        fail.append(f"read timeout in code {cm.DEFAULT_READ_TIMEOUT_S} != sheet {sheet['harness']['read_timeout_s']}")
    if hm.MODEL != sheet["model"]:
        fail.append(f"program model {hm.MODEL!r} != sheet model {sheet['model']!r}")
    obs["code_read_timeout_s"] = cm.DEFAULT_READ_TIMEOUT_S


def _subset_equal(sent, want):
    if isinstance(want, dict):
        return isinstance(sent, dict) and all(_subset_equal(sent.get(k), v) for k, v in want.items())
    return sent == want


def check_live(sheet, fail, obs):
    from cartographer.exec import client as cm
    from cartographer.exec.pricing import cost_usd
    import halo_map as hm
    c = hm.client()
    tools = [{"type": "function", "function": {
        "name": "multiply", "description": "Multiply two integers and return the product.",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                       "required": ["a", "b"]}}}]
    msgs = [{"role": "system", "content": "You are a careful assistant. Use the tools when they help."},
            {"role": "user", "content": "What is 1234 times 5678? Use the multiply tool."}]
    spent = 0.0
    r = c.chat_turn(sheet["model"], msgs, tools, max_tokens=3000, temperature=0.0)  # sheet overrides temperature
    spent += cost_usd(sheet["model"], r.tokens_in, r.tokens_out)
    sent = dict(cm.LAST_REQUEST)
    obs["live_request_sent"] = sent
    if r.error:
        fail.append(f"API rejected the request (a sheet setting may be unsupported): {r.error}")
        obs["live_cost_usd"] = spent
        return
    for k, v in sheet["request"].items():
        if not _subset_equal(sent.get(k), v):
            fail.append(f"request field {k}: sent {sent.get(k)!r}, sheet says {v!r}")
    n_reason = len(r.reasoning or "")
    obs["live_reasoning_chars"] = n_reason
    obs["live_tool_calls"] = len(r.tool_calls)
    obs["live_finish"] = r.finish_reason
    if sheet["expect"]["reasoning"] and n_reason == 0:
        fail.append("thinking should be ON but the reply has no reasoning")
    if not sheet["expect"]["reasoning"] and n_reason > 0:
        fail.append(f"thinking should be OFF but the reply has {n_reason} reasoning chars")
    if not r.tool_calls:
        fail.append(f"the model did not call the tool (finish={r.finish_reason}); tool calling may be broken")
    elif sheet["harness"].get("keep_reasoning"):
        am = {"role": "assistant", "content": r.text or "", "tool_calls": r.message.get("tool_calls"),
              "reasoning_content": r.reasoning}
        msgs2 = msgs + [am] + [{"role": "tool", "tool_call_id": cid, "content": "7006652"}
                               for cid, _, _ in r.tool_calls]
        r2 = c.chat_turn(sheet["model"], msgs2, tools, max_tokens=3000, temperature=0.0)
        spent += cost_usd(sheet["model"], r2.tokens_in, r2.tokens_out)
        obs["live_followup_prompt_tokens"] = r2.tokens_in
        if r2.error:
            fail.append(f"sending reasoning back was rejected: {r2.error}")
    obs["live_cost_usd"] = round(spent, 4)


def check_recorder(sheet, fail, obs):
    from cartographer.exec.client import ToolChatResult
    from cartographer.repo.compose import RepoParams
    from cartographer.repo.evaluator import RepoFixEvaluator
    from cartographer.store.store import ResultsStore
    import halo_map as hm

    long_reason = "step " * 1500  # 7,500 chars: must survive unclipped

    class FakeModel:
        def __init__(self):
            self.n = 0

        def chat_turn(self, model, messages, tools=None, max_tokens=16000, temperature=0.0, stop=None):
            self.n += 1
            if self.n == 1:
                tc = [{"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]
                return ToolChatResult(message={"role": "assistant", "content": "Let me look.", "tool_calls": tc},
                                      tool_calls=(("c1", "list_files", "{}"),), text="Let me look.", tokens_in=10,
                                      tokens_out=10, latency_ms=1.0, error=None, finish_reason="tool_calls",
                                      reasoning=long_reason)
            return ToolChatResult(message={"role": "assistant", "content": "I am done."}, tool_calls=(),
                                  text="I am done.", tokens_in=10, tokens_out=5, latency_ms=1.0, error=None,
                                  finish_reason="stop", reasoning="final thought")

    def on_task(env, task, config):
        env.max_calls_per_turn = int(config.get("per_turn", 1))

    hz = sheet["harness"]
    cfg = dict(hm.BASE, tool_budget=hz["tool_budget"], per_turn=hz["per_turn"])
    tmp = tempfile.mkdtemp(prefix="preflight-")
    old_dir = os.environ.get("HALO_TRACE_DIR")
    os.environ["HALO_TRACE_DIR"] = tmp
    try:
        store = ResultsStore(os.path.join(tmp, "pf.sqlite"))
        ep_cap = float(hz["episode_cap_usd"])
        ev = RepoFixEvaluator(FakeModel(), sheet["model"], store, "preflight", ep_cap + 0.5, base=RepoParams(),
                              max_tokens=hz["max_tokens"], protocol="native", episode_wall_s=60,
                              retry_max_tokens=hz["retry_max_tokens"] or None, on_task=on_task)
        ev(cfg, 424242, run_suffix="/rec")
        files = [f for f in os.listdir(tmp) if f.endswith(".jsonl")]
        if len(files) != 1:
            fail.append(f"recorder wrote {len(files)} trace files, expected 1")
            return
        line = json.loads(open(os.path.join(tmp, files[0])).read().splitlines()[0])
        msgs, log = line["messages"], line["turn_log"]
        roles = [m["role"] for m in msgs]
        obs["recorder_roles"] = roles
        if roles[:4] != ["system", "user", "assistant", "tool"]:
            fail.append(f"saved conversation is incomplete: roles {roles}")
        if len(log) != 2 or len(log[0].get("reasoning", "")) != len(long_reason):
            fail.append("saved reasoning is missing or clipped")
        if hz.get("keep_reasoning") and msgs[2].get("reasoning_content") != long_reason:
            fail.append("keep_reasoning is on but the reasoning was not sent back to the model")
        if not hz.get("keep_reasoning") and "reasoning_content" in msgs[2]:
            fail.append("keep_reasoning is off but reasoning was sent back")
        if "list_files" not in json.dumps(log[0]["tool_calls"]) or len(msgs[3].get("content", "")) < 5:
            fail.append("tool call or tool result missing from the saved attempt")
        for k in ("verdict", "tools", "settings_hash", "trial_seed", "task_seed"):
            if line.get(k) in (None, ""):
                fail.append(f"saved attempt lacks `{k}`")
        if "diff" not in line:  # the fake model edits nothing, so the diff is present but empty
            fail.append("saved attempt lacks `diff`")
        if line.get("settings_hash") != os.environ.get("HALO_SETTINGS_HASH"):
            fail.append("saved attempt does not carry the active sheet hash")
        # budget guard: an attempt whose worst case would pass the total cap must not start
        ev2 = RepoFixEvaluator(FakeModel(), sheet["model"], store, "preflight-cap", ep_cap * 0.5, base=RepoParams(),
                               max_tokens=hz["max_tokens"], protocol="native", episode_wall_s=60, on_task=on_task)
        ev2(cfg, 424243, run_suffix="/cap")
        if not ev2.capped or ev2.call_count != 0:
            fail.append("budget guard let an attempt start although its worst case passes the total cap")
        obs["recorder_ok_checks"] = "conversation, reasoning, tool results, verdict, diff, hash, budget guard"
    finally:
        if old_dir is None:
            os.environ.pop("HALO_TRACE_DIR", None)
        else:
            os.environ["HALO_TRACE_DIR"] = old_dir


def run(path, offline):
    sheet = hs.apply(path)
    print(f"\n=== {sheet['name']} ({os.path.basename(path)})\n{hs.table(sheet)}\n", flush=True)
    fail, obs = [], {}
    check_code(sheet, fail, obs)
    check_recorder(sheet, fail, obs)
    if not offline and not fail:
        check_live(sheet, fail, obs)
    ok = not fail
    print(json.dumps(obs, indent=1, default=str))
    print(("PASS" if ok else "FAIL") + f"  {sheet['name']}" + ("" if ok else "\n  - " + "\n  - ".join(fail)))
    if not offline:
        os.makedirs(hs.STAMP_DIR, exist_ok=True)
        h = os.environ["HALO_SETTINGS_HASH"]
        json.dump({"ok": ok, "failures": fail, "observations": obs, "time": time.time(), "sheet": path,
                   "sheet_name": sheet["name"], "hash": h}, open(hs.stamp_path(h), "w"), indent=1, default=str)
    for k in ("HALO_SETTINGS", "HALO_SETTINGS_HASH", "HALO_KEEP_REASONING", "HALO_TRUNC_CONTINUE",
              "HALO_EPISODE_CAP_USD", "HALO_TRACE_DIR"):
        os.environ.pop(k, None)  # the next sheet starts clean
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", action="append", required=True)
    ap.add_argument("--offline", action="store_true", help="free checks only; writes no stamp")
    a = ap.parse_args()
    os.chdir(hs.ROOT)
    results = [run(p, a.offline) for p in a.settings]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
