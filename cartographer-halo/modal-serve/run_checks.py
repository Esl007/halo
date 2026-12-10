"""The 7 serving checks against the Modal vLLM endpoint. Tiny requests only (a few hundred tokens each).

  python run_checks.py https://<workspace>--qwen38-serve-serve.modal.run

Writes checks.json next to this file; VERIFIED.md is written from it afterward.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/")
KEY = "halo-smoke-7f3a91c2"
MODEL = "Qwen/Qwen3.8-27B"
TOOLS = [{"type": "function", "function": {
    "name": "multiply", "description": "Multiply two integers and return the product.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   "required": ["a", "b"]}}}]
OUT = {}


def post(path, body, timeout=240):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t0


def chat(think, msgs, max_tokens=800, extra=None):
    body = {"model": MODEL, "messages": msgs, "tools": TOOLS, "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": think}}
    body.update(extra or {})
    return post("/v1/chat/completions", body)


MSGS = [{"role": "system", "content": "You are a careful assistant. Use the tools when they help."},
        {"role": "user", "content": "What is 1234 times 5678? Use the multiply tool."}]

# 1. models endpoint
req = urllib.request.Request(BASE + "/v1/models", headers={"Authorization": f"Bearer {KEY}"})
with urllib.request.urlopen(req, timeout=60) as r:
    OUT["models"] = [m["id"] for m in json.load(r)["data"]]

# 2. thinking ON with tools -> reasoning present (THE Nebius check)
d, dt = chat(True, MSGS)
m = d["choices"][0]["message"]
OUT["think_on"] = {"reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
                   "tool_calls": len(m.get("tool_calls") or []), "latency_s": round(dt, 1),
                   "finish": d["choices"][0].get("finish_reason")}

# 3. thinking OFF -> zero reasoning
d2, dt2 = chat(False, MSGS)
m2 = d2["choices"][0]["message"]
OUT["think_off"] = {"reasoning_chars": len(m2.get("reasoning_content") or m2.get("reasoning") or ""),
                    "tool_calls": len(m2.get("tool_calls") or []), "latency_s": round(dt2, 1)}

# 4. structured tool call with valid JSON args
tc = (m.get("tool_calls") or [{}])[0]
try:
    args = json.loads(tc.get("function", {}).get("arguments") or "{}")
    OUT["tool_structured"] = {"name": tc.get("function", {}).get("name"), "args_valid_json": True, "args": args}
except ValueError:
    OUT["tool_structured"] = {"args_valid_json": False}

# 5. multi-turn with reasoning_content sent back + tool result
am = {"role": "assistant", "content": m.get("content") or "", "tool_calls": m.get("tool_calls"),
      "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or ""}
msgs2 = MSGS + [am] + [{"role": "tool", "tool_call_id": t["id"], "content": "7006652"}
                       for t in (m.get("tool_calls") or [])]
d3, dt3 = chat(True, msgs2)
m3 = d3["choices"][0]["message"]
OUT["multi_turn"] = {"ok": True, "answer_has_7006652": "7006652" in (m3.get("content") or ""),
                     "reasoning_chars": len(m3.get("reasoning_content") or m3.get("reasoning") or ""),
                     "latency_s": round(dt3, 1)}

# 6. full sampling set accepted
d4, _ = chat(False, MSGS, extra={"min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0})
OUT["sampling_accepted"] = "choices" in d4

# 7. throughput: one ~1200-token generation, timed
d5, dt5 = post("/v1/chat/completions", {
    "model": MODEL, "messages": [{"role": "user", "content": "Write a detailed 800-word explanation of how a "
                                  "hash map handles collisions."}],
    "max_tokens": 1200, "temperature": 1.0, "chat_template_kwargs": {"enable_thinking": False}})
u = d5.get("usage", {})
OUT["throughput"] = {"completion_tokens": u.get("completion_tokens"), "wall_s": round(dt5, 1),
                     "tok_per_s": round((u.get("completion_tokens") or 0) / dt5, 1)}

print(json.dumps(OUT, indent=1))
ok = (OUT["think_on"]["reasoning_chars"] > 0 and OUT["think_off"]["reasoning_chars"] == 0
      and OUT["think_on"]["tool_calls"] > 0 and OUT["tool_structured"]["args_valid_json"]
      and OUT["sampling_accepted"])
OUT["verdict"] = "PASS" if ok else "FAIL"
json.dump(OUT, open(__file__.rsplit("/", 1)[0] + "/checks.json", "w"), indent=1)
print("VERDICT:", OUT["verdict"])
