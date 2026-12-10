"""Merge a trained LoRA adapter into the bf16 base weights on the volume (no GPU needed).

Why merge instead of serving the adapter: vLLM's LoRA path does not cover the Qwen3.8 hybrid
(Gated DeltaNet) modules our adapter targets, and the merged model serves through the already-verified
serve_qwen.py setup with zero new serving risk. The merged copy gets the STRIPPED serving template
(chat_template.jinja from the base dir), never the training template with {% generation %} tags.

  modal run merge_adapter.py::merge --run-name sft1     # -> /vol/qwen38-sft1 (~55 GB on the volume)
"""

import modal

VOL_NAME = "qwen38-weights"
BASE_DIR = "/vol/qwen38"

app = modal.App("qwen38-merge")
vol = modal.Volume.from_name(VOL_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.57", "peft>=0.17", "accelerate")
    .env({"PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, memory=131072, cpu=16)
def merge(run_name: str = "sft1"):
    import shutil
    import time

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()

    def log(m):
        print(f"[{int(time.time() - t0):4d}s] {m}", flush=True)

    out_dir = f"/vol/qwen38-{run_name}"
    adapter_dir = f"/vol/adapters/{run_name}"
    log(f"loading base (bf16, CPU) from {BASE_DIR}...")
    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, torch_dtype=torch.bfloat16)
    log("attaching adapter...")
    model = PeftModel.from_pretrained(model, adapter_dir)
    log("merging...")
    model = model.merge_and_unload()
    log(f"saving merged model to {out_dir} (~55 GB)...")
    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    tok = AutoTokenizer.from_pretrained(BASE_DIR)  # the base dir carries the STRIPPED serving template
    tok.save_pretrained(out_dir)
    # belt and braces: force the serving template file into the merged dir, never the training one
    shutil.copyfile(f"{BASE_DIR}/chat_template.jinja", f"{out_dir}/chat_template.jinja")
    vol.commit()
    log(f"done; committed {out_dir}")
