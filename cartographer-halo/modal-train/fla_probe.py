"""CPU-only probe (cents): same trainer image, why does transformers bind the torch reference instead of fla?"""
import modal
import train_grpo as tg

app = modal.App("qwen38-fla-probe")


@app.function(image=tg.image, cpu=2, memory=8192, timeout=600, retries=0)
def probe():
    import importlib, traceback, subprocess
    out = {}
    out["pip"] = subprocess.run("pip list 2>/dev/null | grep -i -E 'torch|triton|transformers|flash|fla|kernels|einops'",
                                shell=True, capture_output=True, text=True).stdout
    for m in ("fla", "fla.ops", "fla.ops.gated_delta_rule"):
        try:
            mod = importlib.import_module(m)
            out[m] = "ok " + str(getattr(mod, "chunk_gated_delta_rule", ""))[:80]
        except Exception:
            out[m] = traceback.format_exc()[-1500:]
    try:
        from transformers.integrations import hub_kernels as hk
        out["resolve"] = repr(hk.resolve_internal_import(importlib.import_module("fla"),
                                                         "ops.gated_delta_rule.chunk_gated_delta_rule"))
    except Exception:
        out["resolve"] = traceback.format_exc()[-1500:]
    return out


@app.local_entrypoint()
def main():
    for k, v in probe.remote().items():
        print("=====", k, "\n", v)
