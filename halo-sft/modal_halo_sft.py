"""Halo SFT of Qwen/Qwen3.8-27B on Modal, in Halo's own 1.3.1 Hopper image.

Three steps, each its own call, each run only on the participant's go-ahead:

  modal run halo-sft/modal_halo_sft.py::prep          # CPU only: Halo's prepare_dataset.py bakes the exact training
                                                      # tokens + loss mask, then we audit every trained span (~cents)
  modal run halo-sft/modal_halo_sft.py::train --smoke # one H200, 4 optimizer steps on the 16 LONGEST rows (worst-case
                                                      # memory), prints step time + peak memory (~$2-3)
  modal run halo-sft/modal_halo_sft.py::train         # one H200, the full run (3 epochs)

Weights: the bf16 Qwen/Qwen3.8-27B already on our Modal volume `qwen38-weights` at /vol/qwen38 (downloaded from the Hub,
2026-12-04), passed as model_name_or_path so nothing is downloaded again. Outputs go to /vol/halo-sft/<run>.
The recipe itself is halo-sft/qwen3.8-27b-cartographer-lora.yaml; this file only mounts data, sets paths and launches
`halo launch sft` (the image's Halo 1.3.1 at /workspace).
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("halo-sft-qwen38")
vol = modal.Volume.from_name("qwen38-weights")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({
        "HALO_IN_CONTAINER": "1",
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        "TMPDIR": "/tmp",
        "HF_HUB_OFFLINE": "1",
    })
    .add_local_dir(str(HERE), "/workspace/halo-sft", copy=True,
                   ignore=["**/__pycache__/**", "data/**", "data-smoke/**"])
    .add_local_dir(str(HERE / "data"), "/workspace/data", copy=True)
    .add_local_dir(str(HERE / "data-smoke"), "/workspace/data-smoke", copy=True)
)

MODEL = "/vol/qwen38"
CONFIG = "/workspace/halo-sft/qwen3.8-27b-cartographer-lora.yaml"
PREP_KNOBS = [
    "--model_name_or_path", MODEL, "--max_length", "16384",
    "--conversation_field", "messages", "--tools_field", "tools",
    "--train_on_completions_only", "true", "--assistant_message_template", "<|im_start|>assistant\n",
    "--chat_template", "/workspace/halo-sft/qwen38-thinking-off.jinja",
]


def sh(cmd, cwd="/workspace"):
    import subprocess
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=32768, timeout=40 * 60, retries=0)
def prep():
    """Bake data with Halo's own pipeline, then audit the masks: every trained span must start at the assistant marker
    and end at <|im_end|>, and no tool output / user / system text may be trained."""
    import shutil

    from datasets import load_dataset, load_from_disk
    from transformers import AutoTokenizer

    out = "/vol/halo-sft/data-baked"
    for src, dst in (("/workspace/data", out), ("/workspace/data-smoke", "/vol/halo-sft/data-smoke-baked")):
        # prepare_dataset.py reads a local directory only as a save_to_disk Dataset/DatasetDict: the two JSONL files
        # become one DatasetDict, rows unchanged, train/test split kept
        dd = f"/tmp/{Path(src).name}-dd"
        load_dataset("json", data_files={"train": f"{src}/train.jsonl", "test": f"{src}/test.jsonl"}).save_to_disk(dd)
        shutil.rmtree(dst, ignore_errors=True)
        sh(["python", "scripts/before_training/prepare_dataset.py", "--input", dd, "--output", dst, *PREP_KNOBS])
    vol.commit()

    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    marker = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    ds = load_from_disk(out)
    report = {}
    for split in ds:
        rows = ds[split]
        trained = total = spans = 0
        bad = []
        for i, r in enumerate(rows):
            ids, lab = list(r["input_ids"]), list(r["labels"])
            total += len(ids)
            k = 0
            while k < len(ids):
                if lab[k] == -100:
                    k += 1
                    continue
                j = k
                while j < len(ids) and lab[j] != -100:
                    j += 1
                span = ids[k:j]
                text = tok.decode(span)
                spans += 1
                trained += len(span)
                ok_start = span[:len(marker)] == marker or ids[max(0, k - len(marker)):k] == marker
                ok_end = span[-1] == im_end
                leak = any(s in text for s in ("<tool_response>", "<|im_start|>user", "<|im_start|>system"))
                if not (ok_start and ok_end) or leak:
                    bad.append((i, ok_start, ok_end, leak, text[:120]))
                k = j
        report[split] = {"rows": len(rows), "tokens": total, "trained_tokens": trained, "spans": spans,
                         "bad_spans": len(bad), "first_bad": bad[:3]}
        print(split, report[split], flush=True)
        if split == "train" and len(rows):
            r = rows[0]
            ids, lab = list(r["input_ids"]), list(r["labels"])
            k = next(i for i, x in enumerate(lab) if x != -100)
            print("row 0, text before first trained token:", repr(tok.decode(ids[max(0, k - 40):k])))
            print("row 0, first trained span:", repr(tok.decode([t for t in ids[k:k + 80]])))
    return report


@app.function(image=image, volumes={"/vol": vol}, gpu="H200", cpu=8, memory=131072, timeout=5 * 3600, retries=0)
def train(smoke: bool = False, run: str = ""):
    import os
    import shutil
    import time

    run = run or ("smoke" if smoke else "full")
    out = f"/vol/halo-sft/{run}"
    if not smoke and os.path.exists(f"{out}/DONE"):
        raise SystemExit(f"{out} already finished - refusing to retrain")
    vol.reload()
    src = "/vol/halo-sft/data-smoke-baked" if smoke else "/vol/halo-sft/data-baked"
    if not os.path.exists(f"{src}/metadata.json"):
        raise SystemExit(f"{src} missing - run prep first")
    shutil.rmtree("/workspace/data-baked", ignore_errors=True)
    shutil.copytree(src, "/workspace/data-baked")
    over = [f"--model_name_or_path={MODEL}", f"--output_dir={out}", "--report_to=none"]
    if smoke:
        over += ["--max_steps=4", "--save_strategy=no", "--eval_strategy=no", "--logging_steps=1"]
    t0 = time.time()
    sh(["halo", "launch", "sft", CONFIG, "-n", "1", *over])
    print(f"[halo-sft] {run} finished in {int(time.time() - t0)} s", flush=True)
    if not smoke:
        open(f"{out}/DONE", "w").write(str(int(time.time())))
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=131072, timeout=2 * 3600, retries=0)
def merge(run: str = "full", adapter_subdir: str = ""):
    """Halo's own export path for a text_only_model LoRA run: merge-peft-adapters folds the adapter into the base in
    memory (a text_only_model adapter's keys are the CausalLM class's, which only the in-memory load maps; the streaming
    merge refuses them), then reattach-vision-tower restores the multimodal layout (vision tower, base MTP head,
    processor files) so the result serves exactly like Qwen/Qwen3.8-27B (vllm serve ... --language-model-only)."""
    import json
    import os
    import shutil

    vol.reload()
    adapter = f"/vol/halo-sft/{run}" + (f"/{adapter_subdir}" if adapter_subdir else "")
    if not os.path.exists(f"{adapter}/adapter_model.safetensors"):
        raise SystemExit(f"no adapter_model.safetensors in {adapter}: {sorted(os.listdir(adapter))}")
    print("adapter_config:", json.load(open(f"{adapter}/adapter_config.json")), flush=True)
    text_out, full_out = f"/vol/halo-sft/{run}-merged-text", f"/vol/halo-sft/{run}-merged"
    for d in (text_out, full_out):
        shutil.rmtree(d, ignore_errors=True)
    sh(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", text_out])
    sh(["python", "scripts/after_training/reattach_vision_tower.py", "--input_dir", text_out, "--model_id", MODEL,
        "--output_dir", full_out])
    shutil.rmtree(text_out, ignore_errors=True)
    cfg = json.load(open(f"{full_out}/config.json"))
    base = json.load(open(f"{MODEL}/config.json"))
    print("merged architectures:", cfg.get("architectures"), "base:", base.get("architectures"), flush=True)
    print("merged files:", sorted(os.listdir(full_out)), flush=True)
    open(f"{full_out}/MERGED_DONE", "w").write("1")
    vol.commit()
