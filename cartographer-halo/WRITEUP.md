# Thinking off, fixes on: teaching Qwen3.8-27B to repair multi-file Python bugs without reasoning tokens

White Circle Halo Competition · track `ft-hf` · model `Qwen/Qwen3.8-27B` · Team lead: @Esl007

Model: [Easy009/qwen3.8-27b-cartographer-halo](https://huggingface.co/Easy009/qwen3.8-27b-cartographer-halo) · Training data: [Easy009/cartographer-halo-lessons](https://huggingface.co/datasets/Easy009/cartographer-halo-lessons) · Code: [github.com/Esl007/halo, branch work](https://github.com/Esl007/halo/tree/work) · Agent trajectories: [Easy009/cartographer-halo-trajectories](https://huggingface.co/datasets/Easy009/cartographer-halo-trajectories)

## What and why

Qwen3.8-27B is a strong agent with thinking on, but thinking costs tens of thousands of tokens per task. With thinking
off it is cheap and nearly useless as a coding agent. We post-trained it with Halo so that **thinking-off matches
thinking-on** on one useful, checkable job: repairing a bug in a small multi-file Python repository through tools
(`list_files`, `read_file`, `edit_file`, `write_file`, `run_tests`), with hidden tests deciding pass or fail.

On our frozen 200-repo exam, all runs on our own bf16 vLLM servers:

| Model (thinking OFF unless stated) | Passes /200 (mean of 3 seeds) | Output tokens per repo |
|---|---|---|
| Base Qwen3.8-27B | 6.7 (3.3%) | ~4.6k |
| **Halo SFT (submitted)** | **149.0 (74.5%)**, seeds 148/143/156 | ~4.3k |
| Base Qwen3.8-27B, thinking ON (1 seed) | 144 (72%) | ~30.0k |

## The task and the eval

Tasks come from Cartographer's repo generator (`cartographer-halo/cart-eval/`): each seed builds a small Python
repository with a planted bug and a failing visible test. Eight kinds, 25 repos each in the exam: base, mod8, mod12
(4/8/12 modules), dist3 (bug three calls from the failure), lookalike (look-alike names), clone (a cloned decoy
function), distractors (unrelated modules), two_bugs (two independent bugs). A pass needs the visible and hidden tests
green **and** a hardened ground-truth check: the bug's file must equal the reference fix by AST and every other file
must stay as it was, so constant-fudging a test cannot pass (the check rejected about 11% of naive passes during data
generation).

The exam is 200 repos on seeds 900000+, frozen in `results/halo-map/exam-manifest.json` before any training; every
training seed is below 900000 and the data builder refuses exam seeds. We also checked text overlap: the closest
training prompt to any exam prompt has Jaccard similarity 0.478 on word 5-grams, the same as two different exam items
have with each other (0.457), so the overlap is the shared prompt template only.

`eval_command` (`python scripts/halo_eval.py --model <model> --seed <n>`) boots its own vLLM server for the model
(served name always `Qwen/Qwen3.8-27B`, the stripped hub chat template), runs the 200 items with thinking off at the
model card's instruct sampling, and prints per-kind passes and `TOTAL`.

## Method

1. **Map the failure (Nebius Token Factory).** Untrained thinking-off Qwen reads files and never commits an edit: 1 of 24
   repos on our gate set. With thinking on it solves most of them (14 of 16 on the hard set), so its reasoning traces
   are the teacher.
2. **Teacher data.** Qwen3.8-27B with thinking ON (Nebius) attempted training repos; graded wins became thinking-OFF
   lessons with the reasoning removed (135 lessons). The exporter keeps only clean passes: no loops, at most 40 calls,
   at most two lessons per repo, and the ground-truth fudge check.
3. **Self-imitation (Modal).** Our fine-tunes attempted new training repos with thinking off; their graded wins were
   added (two rounds, the second aimed at the weak two-bug kind). Together: 312 lessons.
4. **Online GRPO (Modal, outside Halo).** Three rounds of multi-turn GRPO from our pre-Halo SFT model (a live vLLM LoRA
   server and a trainer on H200s). It improved the exam score (table below), but it ran on our own scripts, not on Halo.
5. **Halo SFT (the submission).** One Halo 1.3.1 LoRA SFT run on 629 lessons: the 312 above plus 317 graded wins of the
   GRPO policy itself on training repos (practice repos, and our held-out and fresh dev sets on seeds 180000+/183000+),
   so the Halo model learns the GRPO policy's behaviour. Recipe: `halo-sft/qwen3.8-27b-cartographer-lora.yaml`.
   - LoRA r32, alpha 64, all linear layers of the text tower (`text_only_model`), lr 1e-4 cosine, 3 epochs, 8 rows per
     step, rows over 16,384 tokens dropped: 551 training rows, 3.71M tokens per epoch, 0.96M of them trained.
   - Data baked by Halo's `prepare_dataset.py`; we audited every trained span: all 4,729 start at the assistant
     marker and end at `<|im_end|>`, and none contains tool output, user or system text.
   - Chat template: Halo's SFT render passes no `enable_thinking`, and the hub template defaults to thinking ON, which
     adds a "Reasoning effort is set to xhigh" system line the thinking-off eval never shows. We pinned a copy that
     only defaults `enable_thinking` to false (`halo-sft/qwen38-thinking-off.jinja`, two lines). Every training row is
     byte-identical to what the eval server renders (629/629 rows; all 5,659 served prompts are prefixes of their
     training text).
   - Halo 1.3.1 on one H200 (Modal), 83 minutes. Exported with Halo's `merge_peft_adapters.py` and
     `reattach_vision_tower.py`, so the checkpoint has the base's architecture and serves exactly like it.

## Results

Frozen 200-repo exam, thinking off, maker's instruct sampling, own bf16 vLLM servers, 3 seeds each unless stated.

| kind (passes /25, mean) | Base | sft (pre-Halo) | GRPO r3 (pre-Halo) | **Halo SFT** | Base thinking ON (1 seed) |
|---|---|---|---|---|---|
| base | 1.0 | 20.3 | 19.7 | 20.0 | 20 |
| mod8 | 1.0 | 15.7 | 18.7 | 19.3 | 18 |
| mod12 | 1.0 | 15.3 | 17.0 | 16.7 | 22 |
| dist3 | 0.3 | 16.3 | 19.0 | 17.0 | 19 |
| lookalike | 1.7 | 20.3 | 22.7 | 21.0 | 22 |
| clone | 0.7 | 20.0 | 22.0 | 22.7 | 18 |
| distractors | 1.0 | 20.7 | 19.0 | 21.0 | 20 |
| two_bugs | 0.0 | 10.0 | 8.3 | 11.3 | 5 |
| **TOTAL /200** | **6.7** | **138.7** | **146.3** | **149.0** | **144** |

- Seeds: base 11/6/3, sft 143/131/142, GRPO r3 152/141/146, Halo SFT 148/143/156.
- Halo SFT vs the pre-Halo sft model, repo by repo over the 3 seeds: 93 wins, 62 losses (sign test p ~ 0.016). Halo
  SFT vs GRPO r3: 79 wins, 71 losses (p ~ 0.57), a tie: training on the GRPO policy's own wins carried its gain into
  the Halo model. Repos passed in at least 2 of 3 seeds: base 2, sft 149, GRPO r3 153, Halo SFT 156.
- Thinking ON on the same bf16 weights scores 144 at ~30k output tokens per repo; Halo SFT with thinking off uses
  ~4.3k (base 4.6k, sft 4.7k, GRPO r3 4.8k). An earlier thinking-on run through Nebius's 4-bit serving scored 150.
- Two-bug repos stay the weakest kind for every model: Halo SFT 11.3/25 is the best of them, thinking-on 5/25.
  The typical failure is fixing one bug and stopping.
- Per-repo verdicts and token counts of every run: `cartographer-halo/results/exam-results.json`.

## How to reproduce

```bash
# data (from the recorded, graded episodes; rebuilds the exact dataset byte for byte)
python3 halo-sft/build_dataset.py halo-sft/data <lessons-r3.jsonl> <r3 lesson dirs>
# bake + audit, then train (Modal, Halo 1.3.1 image, one H200)
modal run halo-sft/modal_halo_sft.py::prep
modal run halo-sft/modal_halo_sft.py::train
modal run halo-sft/modal_halo_sft.py::merge --run full --adapter-subdir checkpoint-207
# on any H200 node instead: halo launch sft halo-sft/qwen3.8-27b-cartographer-lora.yaml -n 1
# eval (one GPU node with vLLM; 3 seeds per model)
cd cartographer-halo/cart-eval && python scripts/halo_eval.py --model Easy009/qwen3.8-27b-cartographer-halo --seed 0
```

## Third-party materials

- Base model: `Qwen/Qwen3.8-27B` (Hugging Face Hub, bf16, downloaded 2026-12-04), Apache-2.0.
- Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), competition branch at `f46dfdbb`.
- vLLM for serving and eval: our runs used the `vllm/vllm-openai:qwen38` image; the eval command also runs unchanged in Halo's public
  vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` (vLLM 0.32.0), checked with the published checkpoint.
- Training data: generated by `Qwen/Qwen3.8-27B` (thinking on, via Nebius Token Factory) and by our own fine-tunes of it
  (on Modal). No third-party dataset.
- Task generator and grader: Model Cartographer, our own earlier MIT-licensed project (builds_on).

## Platforms used

- **Modal:** all serving, training and evaluation on our own bf16 GPUs (H100/H200): vLLM servers for self-imitation
  data and the exams, the pre-Halo SFT and GRPO runs, and the Halo SFT run, merge and exam. About $219 of
  Modal credit.
- **Nebius Token Factory:** the thinking-on teacher (Qwen3.8-27B) for the 135 teacher lessons, and the early capability
  mapping runs. About $99 of credit.
- **Hugging Face:** the thinking-on reference run on the exam (Inference Providers router, pinned to Nebius), model and
  dataset hosting, this writeup.

## Limits

- One task family, synthetic repos in a restricted Python subset. We did not test on real-world repositories.
- Two-bug repos remain weak (the model stops after the first fix).
- The GRPO gain was learned outside Halo; the Halo model carries it only through the GRPO policy's own winning attempts.
- Thinking-on comparison is one seed; it costs ~6x the output tokens of the thinking-off models.
