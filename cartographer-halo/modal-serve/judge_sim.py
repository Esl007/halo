"""Judge simulation: run the submission's eval_command exactly as a judge would, on a CLEAN GPU node.

Clean container from the same vLLM image, a fresh copy of only the judge-facing repo files (NO env/ secrets,
NO results/ except the frozen exam manifest), base model pulled fresh from Hugging Face (no volume, no cache),
then: python scripts/halo_eval.py --model Qwen/Qwen3.8-27B --limit 8 (one exam item per kind).
Spend rules: ONE H100, hard timeout 45 min, no retries; `modal run` WITHOUT --detach so the app dies with the
client. Teardown is still verified afterwards (modal container list).

  modal run judge_sim.py
"""

import modal

REPO = "/home/tracer_face/halo-comp/cart-eval"
app = modal.App("halo-judge-sim")

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen38", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(f"{REPO}/cartographer", "/repo/cartographer", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/scripts", "/repo/scripts", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/settings", "/repo/settings", copy=True)
    .add_local_file(f"{REPO}/results/halo-map/exam-manifest.json", "/repo/results/halo-map/exam-manifest.json",
                    copy=True)
    .add_local_file(f"{REPO}/pyproject.toml", "/repo/pyproject.toml", copy=True)
)


@app.function(image=image, gpu="H100", timeout=45 * 60, retries=0, memory=65536, cpu=8)  # default disk 512 GiB
def judge(model: str = "Qwen/Qwen3.8-27B", limit: int = 8, seed: int = 0):
    import os
    import subprocess
    import time
    assert not os.path.exists("/repo/env"), "secrets folder must not be in the judge copy"
    t0 = time.time()
    cmd = ["python", "scripts/halo_eval.py", "--model", model, "--limit", str(limit), "--seed", str(seed),
           "--parallel", "8", "--tag", f"judgesim-s{seed}"]
    print("[judge-sim] running:", " ".join(cmd), flush=True)
    # output streams straight into Modal's app logs, so the result survives a dead local client (--detach)
    p = subprocess.run(cmd, cwd="/repo")
    log = "/repo/results/halo-logs/vllm-judgesim-s%d.log" % seed
    tail = "".join(open(log, errors="replace").readlines()[-25:]) if os.path.exists(log) else ""
    print("[judge-sim] vllm log tail:\n" + tail, flush=True)
    print(f"[judge-sim] JUDGE-SIM RC {p.returncode} wall={int(time.time() - t0)}s", flush=True)
    out = ""
    return {"rc": p.returncode, "out": out[-8000:], "vllm_log_tail": tail}


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.8-27B", limit: int = 8, seed: int = 0):
    r = judge.remote(model, limit, seed)
    print("=" * 30, "eval_command output", "=" * 30)
    print(r["out"])
    print("=" * 30, "vllm log tail", "=" * 30)
    print(r["vllm_log_tail"])
    print("JUDGE-SIM RC", r["rc"])
