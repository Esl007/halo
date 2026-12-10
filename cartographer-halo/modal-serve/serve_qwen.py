"""Qwen/Qwen3.8-27B on Modal, bf16, vLLM — serving smoke test for the Halo entry.

Spend rules baked in: single container, one H100, hard timeout 3600 s, scale to zero after 60 s idle.
Weights are downloaded by a CPU-only function into a Volume first, so no GPU minutes are spent downloading.

  modal run serve_qwen.py::download          # CPU-only, ~54 GB HF -> Volume (idempotent)
  modal deploy serve_qwen.py                 # brings up the web server (GPU billing starts on first boot)
  modal app stop qwen38-serve                # teardown — ALWAYS run and verify

vLLM flags from the official recipe (recipes.vllm.ai/Qwen/Qwen3.8-27B, fetched 2026-12-04):
  VLLM_USE_RUST_FRONTEND=1; --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
  (the reasoning parser is "not optional in practice": without it reasoning lands in content)
Image: the recipe's purpose-built vllm/vllm-openai:qwen38 docker image, entrypoint cleared for Modal.
"""

import subprocess

import modal

MODEL = "Qwen/Qwen3.8-27B"
VOL_NAME = "qwen38-weights"
APP_NAME = "qwen38-serve"
PORT = 8000
API_KEY = "halo-smoke-7f3a91c2"  # endpoint gate only, not a secret credential

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    # add_python: Modal could not detect the image's own interpreter (ConflictError, 2026-12-04); Modal's
    # runtime + the download function use this 3.12, while `vllm serve` keeps the image's internal python.
    modal.Image.from_registry("vllm/vllm-openai:qwen38", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_transfer]")
    # RUST frontend removed 2026-12-04: its jinja engine cannot parse this model's chat_template.jinja
    # ({% generation %} statement -> "unknown statement generation", crash at boot). Python frontend handles it.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def download():
    """CPU-only: fetch the weights into the Volume. Safe to re-run; skips existing files."""
    from huggingface_hub import snapshot_download
    p = snapshot_download(MODEL, local_dir="/vol/qwen38", max_workers=8)
    vol.commit()
    import os
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk("/vol/qwen38") for f in fs)
    print(f"downloaded to {p}; volume holds {total / 1e9:.1f} GB")


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H100",
    timeout=3600,            # hard stop: no container lives past 1 h
    scaledown_window=60,     # idle 60 s -> scale to zero
    max_containers=1,        # never more than one GPU
    memory=65536,
    cpu=8,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=1500)
def serve():
    cmd = [
        "stdbuf", "-oL", "-eL",  # line-buffered: window 2's vllm died silently behind full buffering
        "vllm", "serve", "/vol/qwen38",
        "--served-model-name", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--max-model-len", "32768",
        "--language-model-only",     # recipe flag: skip the vision tower (multimodal model, text-only use)
        "--enforce-eager",           # recipe flag: skip CUDA graph capture for reliable fast boot
        "--uvicorn-log-level=info",  # Modal vLLM example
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

    import threading
    threading.Thread(target=scream_on_death, daemon=True).start()
