"""LoRA SFT of Qwen/Qwen3.8-27B on the Halo lessons, on one Modal H100.

Spend rules baked in: one GPU, hard timeout, no retries. The weights live on the `qwen38-weights`
volume (bf16, downloaded 2026-12-04). Training uses the ORIGINAL chat template
(chat_template.jinja.orig): its {% generation %} tags produce the assistant-token mask, so loss is
computed ONLY on the assistant's own tokens, never on tool outputs or prompts. (The serving copy of
the template has those tags stripped because vLLM's renderer rejects them - do not swap the two.)

  modal run train_qwen_lora.py::train --smoke            # ~25 steps on 20 lessons + a generation check (~$3-5)
  modal run train_qwen_lora.py::train --no-smoke --run-name sft1   # the full run (~$5-15)
  (add --qlora if the smoke test shows bf16 does not fit in 80 GB)

Lessons are read from /vol/lessons/lessons.jsonl (upload with:
  modal volume put qwen38-weights results/lessons/plain/lessons.jsonl lessons/lessons.jsonl ).
Hold-out: every lesson whose task_seed % 10 == 0 is evaluation-only, never trained on.
The adapter lands in /vol/adapters/<run_name>/ on the volume.
"""

import modal

APP_NAME = "qwen38-train"
VOL_NAME = "qwen38-weights"
MODEL_DIR = "/vol/qwen38"
MAX_LEN = 16384  # longest lesson renders to ~8k tokens (review, 2026-12-05); 16k is slack, longer is dropped

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.57", "peft>=0.17", "datasets", "accelerate", "bitsandbytes")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
)


def encode_lessons(tok, lessons, log):
    """Render each lesson with the training template and build labels from the assistant-token mask."""
    out = []
    skipped = {"too_long": 0, "no_mask": 0}
    for les in lessons:
        enc = tok.apply_chat_template(
            les["messages"], tools=les.get("tools") or None, enable_thinking=False,
            add_generation_prompt=False, return_dict=True, return_assistant_tokens_mask=True, tokenize=True,
        )
        ids, mask = enc["input_ids"], enc.get("assistant_masks")
        if mask is None or sum(mask) == 0:
            skipped["no_mask"] += 1
            continue
        if len(ids) > MAX_LEN:
            skipped["too_long"] += 1
            continue
        labels = [t if m else -100 for t, m in zip(ids, mask)]
        out.append({"input_ids": ids, "labels": labels,
                    "meta_seed": les["meta"]["task_seed"], "kind": les["meta"]["kind"]})
    log(f"encoded {len(out)} lessons, skipped {skipped}")
    if skipped["no_mask"]:
        raise SystemExit("LESSONS WITHOUT ASSISTANT MASK: the template's {% generation %} tags are not "
                         "producing masks - training would learn nothing. Stop and investigate.")
    return out


# H200 (141 GB), not H100: bf16 LoRA OOM'd on one H100 at loss.backward (sft1 full run, 2026-12-05: the 16k-token
# x ~248k-vocab logits alone are ~7.6 GiB in bf16), which forced sft1 onto 4-bit QLoRA. Modal GPU functions are
# preemptible and crashed ephemeral apps are retried (docs, 2026-12-07): so checkpoints go to the VOLUME every
# epoch, a restart resumes from them, a finished adapter is never retrained, and >3 attempts refuse to run.
@app.function(image=image, volumes={"/vol": vol}, gpu="H200", timeout=4 * 3600, memory=65536, cpu=8)
def train(smoke: bool = True, qlora: bool = False, run_name: str = "smoke", epochs: float = 2.0,
          lr: float = 1e-4, lora_r: int = 16, lessons_file: str = "/vol/lessons/lessons.jsonl"):
    import json
    import os
    import time
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainerCallback, TrainingArguments)

    t0 = time.time()

    def log(msg):
        print(f"[{int(time.time() - t0):4d}s] {msg}", flush=True)

    out_dir = f"/vol/adapters/{run_name}"
    ckpt_dir = f"/vol/checkpoints/{run_name}"
    if os.path.exists(f"{out_dir}/adapter_config.json"):
        log(f"{out_dir} already holds a finished adapter - refusing to retrain (duplicate run / retry)")
        return
    os.makedirs(ckpt_dir, exist_ok=True)
    attempts_file = f"{ckpt_dir}/ATTEMPTS"
    attempts = (int(open(attempts_file).read().strip() or 0) if os.path.exists(attempts_file) else 0) + 1
    open(attempts_file, "w").write(str(attempts))
    vol.commit()
    log(f"attempt {attempts} for run {run_name}")
    if attempts > 3:
        raise SystemExit(f"attempt {attempts} > 3: crash/preemption loop - refusing to burn more GPU time")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.chat_template = open(f"{MODEL_DIR}/chat_template.jinja.orig").read()  # the tagged TRAINING template
    log("tokenizer loaded with the original (generation-tagged) template")

    lessons = [json.loads(ln) for ln in open(lessons_file)]
    log(f"read {len(lessons)} lessons from {lessons_file}")
    train_raw = [l for l in lessons if l["meta"]["task_seed"] % 10 != 0]
    eval_raw = [l for l in lessons if l["meta"]["task_seed"] % 10 == 0]
    if smoke:
        train_raw, eval_raw = train_raw[:20], eval_raw[:4]
    log(f"lessons: {len(train_raw)} train, {len(eval_raw)} held out{' (smoke slice)' if smoke else ''}")
    train_ds = encode_lessons(tok, train_raw, log)
    eval_ds = encode_lessons(tok, eval_raw, log)
    masked = sum(sum(1 for t in ex["labels"] if t != -100) for ex in train_ds)
    total = sum(len(ex["labels"]) for ex in train_ds)
    log(f"assistant tokens: {masked:,} of {total:,} total ({masked / max(total, 1):.1%}) - the loss sees only these")

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16) if qlora else None
    log(f"loading model ({'QLoRA nf4' if qlora else 'bf16'})...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lcfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    log(f"model ready; VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    def collate(batch):
        maxlen = max(len(ex["input_ids"]) for ex in batch)
        pad = tok.pad_token_id or tok.eos_token_id
        ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        lab = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        att = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, ex in enumerate(batch):
            n = len(ex["input_ids"])
            ids[i, :n] = torch.tensor(ex["input_ids"])
            lab[i, :n] = torch.tensor(ex["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    class CommitOnSave(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            vol.commit()  # docs: writes are only guaranteed persisted after commit / normal shutdown
            log(f"checkpoint at step {state.global_step} committed to the volume")

    args = TrainingArguments(
        output_dir=ckpt_dir, per_device_train_batch_size=1,
        gradient_accumulation_steps=2 if smoke else 8,
        max_steps=25 if smoke else -1, num_train_epochs=epochs,
        learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=5 if smoke else 15,
        bf16=True, logging_steps=1 if smoke else 5, report_to=[],
        eval_strategy="no" if smoke else "steps", eval_steps=20, per_device_eval_batch_size=1,
        save_strategy="no" if smoke else "epoch", save_total_limit=2, remove_unused_columns=False, seed=7,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=None if smoke else eval_ds, data_collator=collate,
                      callbacks=[CommitOnSave()])
    resume = any(d.startswith("checkpoint-") for d in os.listdir(ckpt_dir))
    log(f"training starts{' (RESUMING from the latest volume checkpoint)' if resume else ''}")
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    log(f"training done: loss {result.training_loss:.4f}; "
        f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if not smoke:
        log(f"final held-out eval: {trainer.evaluate()}")

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    vol.commit()
    log(f"adapter saved to {out_dir} and committed")

    # generation check: the adapter-carrying model must still speak the protocol (text or a tool call)
    probe = (eval_raw or train_raw)[0]
    cut = next(i for i, m in enumerate(probe["messages"]) if m["role"] == "assistant")
    # apply_chat_template with tokenize=True returns a BatchEncoding (dict), not a tensor: take input_ids
    # (the smoke run crashed here on .shape, 2026-12-05)
    enc = tok.apply_chat_template(probe["messages"][:cut], tools=probe.get("tools") or None,
                                  enable_thinking=False, add_generation_prompt=True, tokenize=True,
                                  return_dict=True, return_tensors="pt")
    ids = enc["input_ids"].to(model.device)
    model.config.use_cache = True
    model.eval()
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=160, do_sample=False)
    text = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=False)
    log(f"generation check ({len(text)} chars):\n{text[:600]}")
    if not text.strip():
        raise SystemExit("GENERATION CHECK FAILED: empty output from the tuned model")
    log("ALL DONE")
