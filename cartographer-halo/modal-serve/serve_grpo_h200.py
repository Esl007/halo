"""GRPO rollout server: ONE H200 serving the current policy, thinking-off traffic from scripts/halo_grpo.py.

Same verified recipe as serve_sft3_h200.py (image, stripped template, parsers, VLLM_USE_RUST_FRONTEND=0,
--max-num-seqs 64, 1 container). What it serves is chosen AT DEPLOY TIME from the local environment and baked into
the image env (so the container sees exactly what the deploy saw):

  GRPO_MODEL_DIR   weights dir on the volume. Default /vol/qwen38-sft3 (round 1 = sft3).
                   MERGE path (default, the verified one): /vol/grpo/merged-r<n>; run_grpo.sh stops the app and
                   redeploys with the next dir, and halo_grpo.py --expect-root refuses a server still on old weights.
  GRPO_LORA=1      LIVE-LOAD path (UNVERIFIED for this hybrid Gated-DeltaNet arch: merge_adapter.py records that
                   vLLM's LoRA path did not cover those modules; vLLM #47639: a partial GDN pack crashes
                   expand_packed_lora). Use ONLY after grpo_preflight.py passes (adapter loads, canary differs, no
                   "not in supported LoRA target modules" / "would be dropped" warnings). Adds --enable-lora,
                   --max-lora-rank 32 (exactly the trained rank) and runtime adapter updating; a sidecar thread
                   reloads the volume every 30 s so adapters committed by the trainer become visible. Adapters are
                   loaded under unique names policy-r<n> and the old one unloaded (halo_grpo.py --serve-op).

  GRPO_MODEL_DIR=/vol/qwen38-sft3 modal deploy serve_grpo_h200.py
  modal app stop qwen38-serve-grpo-h200 -y            # teardown - ALWAYS run and verify (modal container list)

Dead-man switch (deadman.py): the container exits at start if the laptop heartbeat (heartbeat.py) is missing or older
than DEADMAN_GRACE_S (default 900, baked in at deploy), and later SIGKILLs the vLLM process group + os._exit(1) once it
goes stale. vLLM runs as a subprocess of the @modal.web_server function body, so killing its group and exiting the
container's main process ends the container.
"""

import os
import subprocess
import sys
import threading
import time

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # deadman.py lives next to this file

MODEL_DIR = os.environ.get("GRPO_MODEL_DIR", "/vol/qwen38-sft3")
LIVE_LORA = os.environ.get("GRPO_LORA", "0") == "1"
DEADMAN_GRACE_S = os.environ.get("DEADMAN_GRACE_S", "900")  # baked into the image env at deploy
SERVED_NAME = "Qwen/Qwen3.8-27B"  # same served name as every arm: the client prices/configures by name
APP_NAME = os.environ.get("GRPO_APP_NAME", "qwen38-serve-grpo-h200")  # exam 2026-12-09: a 2nd copy serves base
TIMEOUT_H = float(os.environ.get("SERVE_TIMEOUT_H", "3"))
MAX_LEN = os.environ.get("SERVE_MAX_LEN", "131072")  # think-on exam: 262144 (model max)
PORT = 8000
API_KEY = "halo-smoke-7f3a91c2"  # endpoint gate only, not a secret credential

assert MODEL_DIR.startswith("/vol/"), "GRPO_MODEL_DIR must be a directory on the qwen38-weights volume"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("qwen38-weights")

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen38", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1", "VLLM_USE_RUST_FRONTEND": "0",
          "GRPO_MODEL_DIR": MODEL_DIR, "GRPO_LORA": "1" if LIVE_LORA else "0", "DEADMAN_GRACE_S": DEADMAN_GRACE_S, "GRPO_APP_NAME": APP_NAME,
          "SERVE_TIMEOUT_H": str(TIMEOUT_H), "SERVE_MAX_LEN": MAX_LEN,
          **({"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"} if LIVE_LORA else {})})
    .add_local_python_source("deadman")
)


# Dead-man switch + belt and braces: hard timeout 3 h, scaledown 60 s (an idle server scales to zero). No `retries`:
# Modal rejects it on web functions ("Web Functions do not support retries") - they are never retried anyway.
@app.function(image=image, volumes={"/vol": vol}, gpu="H200", timeout=int(TIMEOUT_H * 3600), scaledown_window=60,
              max_containers=1, memory=65536, cpu=8)
@modal.concurrent(max_inputs=48)
@modal.web_server(port=PORT, startup_timeout=1500)
def serve():
    import deadman
    deadman.start("rollout-server")  # FIRST: a missing/stale laptop heartbeat exits before anything loads
    if not os.path.exists(f"{MODEL_DIR}/config.json"):
        raise SystemExit(f"{MODEL_DIR} has no config.json - wrong GRPO_MODEL_DIR or the merge did not finish")
    if MODEL_DIR.startswith("/vol/grpo") and "merged-" in MODEL_DIR and not os.path.exists(f"{MODEL_DIR}/MERGED_DONE"):
        raise SystemExit(f"{MODEL_DIR} has no MERGED_DONE marker - half-written merge, refusing to serve it")
    cmd = [
        "stdbuf", "-oL", "-eL",
        "vllm", "serve", MODEL_DIR,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--max-model-len", MAX_LEN,
        "--max-num-seqs", "64",
        "--language-model-only",
        "--uvicorn-log-level=info",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--api-key", API_KEY,
    ]
    if LIVE_LORA:
        cmd += ["--enable-lora", "--max-lora-rank", "32", "--max-loras", "2"]
        # a restarted/preempted container must come back serving the CURRENT policy, not bare sft3 (2026-12-08):
        # run_grpo.sh writes /vol/grpo/SERVE_LORAS ("name=path" per line) after every adapter load
        try:
            vol.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload at boot: {e!r}", flush=True)
        lf = "/vol/grpo/SERVE_LORAS"
        mods = [ln.strip() for ln in open(lf)] if os.path.exists(lf) else []
        mods = [m for m in mods if "=" in m and os.path.isdir(m.split("=", 1)[1])]
        if mods:
            cmd += ["--lora-modules", *mods]
            print(f"boot-time LoRA modules: {mods}", flush=True)
    print("launching:", " ".join(cmd), flush=True)
    # own session/process group, so the dead-man switch can SIGKILL vLLM and its engine workers in one go
    proc = subprocess.Popen(cmd, start_new_session=True)
    deadman.register_process_group(proc.pid)

    def scream_on_death():
        rc = proc.wait()
        print(f"!!! vllm serve EXITED rc={rc} - server is dead !!!", flush=True)

    threading.Thread(target=scream_on_death, daemon=True).start()

    if LIVE_LORA:
        def reload_loop():
            while proc.poll() is None:
                time.sleep(30)
                try:
                    vol.reload()
                except Exception as e:  # noqa: BLE001 - open files can block a reload; retry next tick
                    print(f"[grpo-serve] volume reload skipped: {e!r}", flush=True)

        threading.Thread(target=reload_loop, daemon=True).start()
