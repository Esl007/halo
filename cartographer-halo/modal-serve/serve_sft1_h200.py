"""Serve MERGED sft1 on ONE H200 (141 GB: ~4x the KV room of an H100, so 16-wide think-off sampling never thrashes).

Identical to the verified serve_qwen.py recipe except: model dir /vol/qwen38-sft1, its own app name,
and NO --enforce-eager (exam-phase caveat in VERIFIED.md: eager costs ~5x throughput; CUDA-graph capture
adds a few boot minutes, repaid across episodes).

  modal deploy serve_sft.py              # GPU billing starts on first request/boot
  modal app stop qwen38-serve-sft1-h200 -y     # teardown - ALWAYS run and verify
"""

import subprocess
import threading

import modal

MODEL_DIR = "/vol/qwen38-sft1"
SERVED_NAME = "Qwen/Qwen3.8-27B"  # same served name as base: the eval client prices and configures by model name; arms differ by URL
APP_NAME = "qwen38-serve-sft1-h200"
PORT = 8000
API_KEY = "halo-smoke-7f3a91c2"  # endpoint gate only, not a secret credential

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("qwen38-weights")

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen38", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, volumes={"/vol": vol}, gpu="H200", timeout=3600, scaledown_window=60,
              max_containers=1, memory=65536, cpu=8)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=1500)
def serve():
    cmd = [
        "stdbuf", "-oL", "-eL",
        "vllm", "serve", MODEL_DIR,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--max-model-len", "131072",  # raised from 32768 (2026-12-05): gate episodes 400d - late-episode prompts + output must fit; hybrid arch keeps KV cheap (16/64 full-attn layers)
        # hybrid Mamba cache fits only 364 decode seqs in the post-weights VRAM; the vLLM default
        # max_num_seqs=1024 makes CUDA-graph capture refuse to start (boot crash, 2026-12-05).
        # 64 >> our parallelism (6) and well under 364. (--enforce-eager hid this check before.)
        "--max-num-seqs", "64",
        "--language-model-only",
        "--uvicorn-log-level=info",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--api-key", API_KEY,
    ]
    print("launching:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)

    def scream_on_death():
        rc = proc.wait()
        print(f"!!! vllm serve EXITED rc={rc} - server is dead !!!", flush=True)

    threading.Thread(target=scream_on_death, daemon=True).start()
