---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - white-circle-halo-competition
  - halo
  - tool-use
  - code-repair
  - sft
size_categories:
  - n<1K
---

# Thinking-off repo-repair lessons for Qwen3.8-27B

**Made for the White Circle Halo Competition** (track `ft-hf`). This is the FULL training set of Easy009/qwen3.8-27b-cartographer-halo.
Team lead: @Esl007. Writeup: https://huggingface.co/spaces/Easy009/cartographer-halo

629 multi-turn tool-use conversations (`train` 579, `test` 50, split by `task_seed % 10 == 0`). Each is a graded,
passing attempt at repairing a bug in a small synthetic multi-file Python repository: the model reads files, edits,
runs the tests, and stops when they pass. Assistant turns carry no reasoning (thinking off).

## Columns

`messages` (OpenAI message list: system, user, assistant with `tool_calls`, tool replies), `tools` (the five tool
schemas), `source`, `kind`, `trial_seed`, `task_seed`.

## Sources

| `source` | Rows | Produced by |
|---|---|---|
| `sft3-lessons` | 312 | 135 wins of Qwen3.8-27B with thinking ON (Nebius Token Factory), reasoning removed; plus our thinking-off fine-tunes' own wins (Modal) |
| `r3-practice` | 46 | wins of our GRPO policy (round 3) on its practice repos |
| `r3-heldout` | 136 | wins of the same policy on our held-out dev set (seeds 180000+) |
| `r3-fresh` | 135 | wins of the same policy on our fresh dev set (seeds 183000+) |

Every row passed the visible and hidden tests and a ground-truth check (the bug's file must match the reference fix by
AST, every other file unchanged). Rows with loops, more than 40 tool calls, tool errors or truncated turns were dropped,
and at most two rows come from any one repo.

## Decontamination

The evaluation exam uses seeds 900000 and above; every row here has a training seed below 900000, and the builder
refuses exam seeds. The closest row to any exam prompt has Jaccard similarity 0.478 on word 5-grams, the same as two
different exam items have with each other (0.457).

## Code

Generator, grader, exporter and builder: `https://github.com/Esl007/halo/tree/{BRANCH}`
(`cartographer-halo/cart-eval/`, `halo-sft/build_dataset.py`).
