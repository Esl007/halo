"""Runs under vLLM's own interpreter inside the preflight container: vLLM version, GDN packed-module mapping, and a
random r32 adapter on the trainer's exact target list (PEFT naming identical to the trainer's saves). Prints ONE json line."""
import json, os, subprocess, sys
sft3, adir, targets = sys.argv[1], sys.argv[2], [t.strip() for t in sys.argv[3].split(",")]
rep = {}
import vllm
rep["vllm_version"] = vllm.__version__
mdir = os.path.join(os.path.dirname(vllm.__file__), "model_executor", "models")
rep["packed_modules_mapping"] = subprocess.run(
    f"grep -n -A14 'packed_modules_mapping' {mdir}/qwen3_5*.py {mdir}/qwen3_next*.py 2>/dev/null | head -80",
    shell=True, capture_output=True, text=True).stdout[-6000:]
rep["lora_grep"] = subprocess.run(
    f"grep -rn 'in_proj_qkv\\|in_proj_z\\|in_proj_ba\\|supported_lora_modules\\|SupportsLoRA' {mdir}/qwen3_5*.py 2>/dev/null | head -40",
    shell=True, capture_output=True, text=True).stdout[-4000:]
try:
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(sft3)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    pm = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"))
    sd = get_peft_model_state_dict(pm)
    gen = torch.Generator().manual_seed(0)
    real = {k: (torch.randn(tuple(v.shape), generator=gen) * 0.02).to(torch.bfloat16) for k, v in sd.items()}
    os.makedirs(adir, exist_ok=True)
    pm.peft_config["default"].save_pretrained(adir)
    save_file(real, f"{adir}/adapter_model.safetensors")
    rep["adapter_tensors"] = len(real)
    rep["adapter_modules"] = sorted({k.split(".")[-3] for k in real})
    rep["adapter_key_example"] = next(iter(real))
except Exception as e:  # noqa: BLE001
    rep["adapter_build"] = f"FAILED: {e!r}"[:600]
print(json.dumps(rep))
