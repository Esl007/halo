# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.8-27B
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius
- Team lead: @Esl007
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen/Qwen3.8-27B with Halo 1.3.1 (LoRA SFT, recipe `halo-sft/qwen3.8-27b-cartographer-lora.yaml`) to
repair bugs in small multi-file Python repositories through tool calls with thinking OFF, where the base model almost
never commits a fix. The 629 training conversations are graded winning attempts: a thinking-on teacher (Qwen3.8-27B via
Nebius Token Factory) and our own fine-tunes and GRPO policy on Modal; no exam seed is in them. The recipe pins a copy of
the hub chat template that only defaults `enable_thinking` to false, because Halo's SFT render passes no
`enable_thinking` and the hub default adds a thinking-on system line the eval never shows; every training row is
byte-identical to the eval server's render. Code: `halo-sft/` (data builder, checks, recipe, Modal launcher) and
`cartographer-halo/` (task generator, grader, eval command, data generation).

## Result

Frozen 200-repo exam, thinking off, 3 seeds: base 6.7 -> 149.0 repos passed out of 200 (mean; seeds 11/6/3 ->
148/143/156). Conditions: one H200 per model, bf16 vLLM, model card instruct sampling (temperature 0.7, top_p 0.8,
top_k 20, presence_penalty 1.5), eval seeds 0/1/2, training seed 7. Thinking ON on the same weights scores 144 at about
7x the output tokens.

Per kind (passes out of 25, mean of 3 seeds, base -> trained): base 1.0 -> 20.0, mod8 1.0 -> 19.3, mod12 1.0 -> 16.7,
dist3 0.3 -> 17.0, lookalike 1.7 -> 21.0, clone 0.7 -> 22.7, distractors 1.0 -> 21.0, two_bugs 0.0 -> 11.3.

## How to reproduce

```bash
cd cartographer-halo/cart-eval && python scripts/halo_eval.py --model Easy009/qwen3.8-27b-cartographer-halo --seed 0
```

One GPU node with vLLM: it runs as is in Halo's public vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` (checked on H200 with the published checkpoint); run it for seeds 0, 1 and 2, and with `--model Qwen/Qwen3.8-27B` for the
base. Training: `halo launch sft halo-sft/qwen3.8-27b-cartographer-lora.yaml -n 1` on one H200 (data from
`halo-sft/build_dataset.py`, baked by `halo-sft/modal_halo_sft.py::prep`).

## What it builds on

https://github.com/Esl007/model-cartographer (Model Cartographer, our own earlier project: the repo generator and
grader).

## Limits

One task family: synthetic repos in a restricted Python subset; not tested on real-world repositories. Two-bug repos
remain the weakest kind. The thinking-on comparison is one seed. Our held-out and fresh dev sets were used as training
data for this model; the official exam never was.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Esl007, 2026-12-10
