---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - white-circle-halo-competition
  - halo
  - tool-use
  - code-repair
datasets:
  - {HF_DATASET}
---

# Qwen3.8-27B · thinking-off repo repair (Halo SFT)

**Made for the White Circle Halo Competition** (track `ft-hf`). Post-trained with [Halo](https://github.com/whitecircle/halo)
1.3.1. Team lead: @Esl007. Writeup: https://huggingface.co/spaces/Easy009/cartographer-halo

A LoRA SFT of `Qwen/Qwen3.8-27B`, merged into the base and exported with Halo's own tools (`merge_peft_adapters.py`,
then `reattach_vision_tower.py`), so it has the base's architecture (`Qwen3_5ForConditionalGeneration`) and serves the
same way. It is trained to repair bugs in small multi-file Python repositories through tool calls **with thinking
off**.

## Results (frozen 200-repo exam, thinking off, 3 seeds)

| Model | Passes /200 (mean) |
|---|---|
| Qwen3.8-27B, thinking off | 6.7 |
| **This model, thinking off** | **149.0** |
| Qwen3.8-27B, thinking on (1 seed) | 144 |

Per-kind results, the eval command and the method are in the writeup and in the code:
`https://github.com/Esl007/halo/tree/{BRANCH}`.

## How to use

Serve with thinking off, the way it was trained and evaluated:

```bash
vllm serve Easy009/qwen3.8-27b-cartographer-halo --served-model-name Qwen/Qwen3.8-27B --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072
# requests: "chat_template_kwargs": {"enable_thinking": false}, temperature 0.7, top_p 0.8, top_k 20,
#           presence_penalty 1.5 (the model card's instruct settings)
```

The repository's `chat_template.jinja` is the hub template with one change: `enable_thinking` defaults to false.
With `enable_thinking` passed explicitly it renders exactly like the hub template.

## Training

- Halo 1.3.1, `halo launch sft halo-sft/qwen3.8-27b-cartographer-lora.yaml`, one H200, 83 minutes.
- LoRA r32 / alpha 64 on every linear layer of the text tower, lr 1e-4 cosine, 3 epochs, 8 rows per step, seed 7.
- Data: {HF_DATASET} (629 conversations, 551 trained after the 16,384-token limit), all graded passes on training
  repos; no exam item.
- The vision tower and the MTP head are the base's, untouched (the MTP head was not trained against this trunk, so
  MTP drafting would accept fewer tokens; outputs are unaffected).

## Limits

One task family (synthetic repos in a restricted Python subset). Not tested on real-world repositories. Two-bug repos
remain the weakest kind.
