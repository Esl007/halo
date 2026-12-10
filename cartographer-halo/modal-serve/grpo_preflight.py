"""GRPO PREFLIGHT (paid, ~25-30 min of one H200 at a time, ~$2.5-3; NOT run without the user's go-ahead).

Answers, before any real round is paid for:
  (a) LoRA live-load on THIS vLLM image for the hybrid Qwen3.5-arch model: vLLM version + its packed-module mapping
      for the GDN layers; serve sft3 with --enable-lora --max-lora-rank 32, live-load a random r32 adapter on the
      EXACT trainer target list (policy-r99); the load must return 200, the canary must DIFFER from base, and the
      vLLM log must have no "not in supported LoRA target modules" / "would be dropped" / traceback lines.
  (b) 4 real think-off episodes (2 repos x 2 tries) at the GRPO rollout sheet (temp 1.0, untruncated) against that
      server, WITH vLLM token ids + logprobs recorded: does return_token_ids give prompt ids? how many turns re-render
      exactly (token-in/token-out holds)?
  (c) the trainer (train_grpo.train_round, measure_only=True) recomputes old log-probs on those episodes: mean / p99 /
      max |logp_vllm - logp_trainer|, entropy, TIS truncation share, which GDN path ran (fast vs torch), and peak VRAM
      of one forward+backward on the longest segment.
Everything lands on the volume under /vol/grpo-preflight/ (report-serve.json, vllm.log, rollouts-r1.jsonl, the
trainer's returned stats) AND in the app logs - never only on a container disk.

  DEADMAN_GRACE_S=180 DEADMAN_TEST=1 modal run --detach grpo_preflight.py   # heartbeat.py must be running first
  then: modal app logs <app id>;  modal container list  (must be 0)
Dead-man switch: every container here starts deadman.start() first (exit if the laptop heartbeat is missing/stale)
and dies GRACE after the heartbeat stops; retries=0; hard caps: serve_and_sample 30 min, the trainer step
max_wall_s 12 min, so the whole preflight is bounded at ~45 min of GPU even with a live laptop.
"""

import json
import os
import subprocess
import sys
import time

import modal

sys.path.insert(0, "/home/tracer_face/halo-comp/modal-train")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # deadman.py
import train_grpo  # noqa: E402  (the trainer app; included below so measure_only runs the real trainer code)

REPO = "/home/tracer_face/halo-comp/cart-eval"
SFT3 = "/vol/qwen38-sft3"
OUT = "/vol/grpo-preflight"
KEY = "halo-smoke-7f3a91c2"  # local in-container gate only
GRACE = os.environ.get("DEADMAN_GRACE_S", "900")  # baked into the images at launch; the live switch test uses 180
DEADMAN_TEST = os.environ.get("DEADMAN_TEST") == "1"

app = modal.App("qwen38-grpo-preflight")
app.include(train_grpo.app)
vol = modal.Volume.from_name("qwen38-weights")

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen38", add_python="3.12")
    .entrypoint([])
    .pip_install("peft>=0.17")
    .env({"PYTHONUNBUFFERED": "1", "VLLM_USE_RUST_FRONTEND": "0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
          "DEADMAN_GRACE_S": GRACE})
    .add_local_dir(f"{REPO}/cartographer", "/repo/cartographer", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/scripts", "/repo/scripts", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/settings", "/repo/settings", copy=True)
    .add_local_file(f"{REPO}/pyproject.toml", "/repo/pyproject.toml", copy=True)
    .run_commands("VPY=$(head -1 $(which vllm) | sed 's/^#!//'); $VPY -m pip install 'peft>=0.17' || $VPY -m pip install --break-system-packages 'peft>=0.17'")
    .add_local_file("/home/tracer_face/halo-comp/modal-serve/preflight_vllm_side.py", "/repo/preflight_vllm_side.py")
    .add_local_python_source("deadman", "train_grpo", "grpo_core")  # non-copy mounts LAST (Modal build-order rule); train_grpo is imported at module level
)


@app.function(image=image, volumes={"/vol": vol}, gpu="H200", timeout=30 * 60, retries=0, memory=131072, cpu=8)
def serve_and_sample():
    import deadman
    deadman.start("preflight-serve")  # FIRST: no fresh laptop heartbeat -> exit before anything loads
    import shutil
    t0 = time.time()
    rep = {}

    def log(m):
        print(f"[preflight {int(time.time() - t0):4d}s] {m}", flush=True)

    assert not os.path.exists("/repo/env"), "secrets must not be in the image"
    os.makedirs(OUT, exist_ok=True)
    # --- vLLM version + GDN mapping + random adapter: run under vLLM's OWN interpreter (the Modal add_python 3.12
    # interpreter has no vllm/torch/transformers - first launch died on `import vllm`, 2026-12-08) ---
    vpy = open(shutil.which("vllm")).readline()[2:].strip()
    rep["vllm_python"] = vpy
    adir = "/tmp/rand-adapter"
    side = subprocess.run([vpy, "/repo/preflight_vllm_side.py", SFT3, adir, train_grpo.TARGETS],
                          capture_output=True, text=True, timeout=900)
    log("vllm-side stderr tail:\n" + side.stderr[-1500:])
    try:
        rep.update(json.loads(side.stdout.strip().splitlines()[-1]))
    except Exception as e:  # noqa: BLE001
        rep["vllm_side"] = f"FAILED rc={side.returncode}: {e!r} :: {side.stdout[-800:]}"
    log(f"vLLM {rep.get('vllm_version')}; adapter: {rep.get('adapter_build') or rep.get('adapter_modules')}\n"
        f"{str(rep.get('packed_modules_mapping'))[:2500]}")
    if not os.path.exists(f"{adir}/adapter_model.safetensors"):
        adir = None

    # --- vLLM with LoRA ---
    vlog = open("/tmp/vllm.log", "w")
    cmd = ["vllm", "serve", SFT3, "--served-model-name", "Qwen/Qwen3.8-27B", "--host", "127.0.0.1", "--port", "8000",
           "--tensor-parallel-size", "1", "--max-model-len", "131072", "--max-num-seqs", "64", "--language-model-only",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--enable-lora", "--max-lora-rank", "32", "--max-loras", "2", "--api-key", KEY]
    proc = subprocess.Popen(cmd, stdout=vlog, stderr=subprocess.STDOUT, start_new_session=True)
    deadman.register_process_group(proc.pid)  # the switch SIGKILLs vLLM's whole tree before exiting
    import urllib.request
    ready = False
    for _ in range(240):
        time.sleep(5)
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                ready = r.status == 200
        except Exception:  # noqa: BLE001
            pass
        if ready:
            break
    rep["vllm_ready_s"] = int(time.time() - t0) if ready else None
    log(f"vLLM ready={ready} rc={proc.poll()}")

    def save():
        vlog.flush()
        shutil.copyfile("/tmp/vllm.log", f"{OUT}/vllm.log")
        json.dump(rep, open(f"{OUT}/report-serve.json", "w"), indent=1)
        vol.commit()

    if not ready:
        save()
        log("vLLM did not come up with --enable-lora: see vllm.log tail:\n" + open("/tmp/vllm.log").read()[-4000:])
        return rep
    sys.path.insert(0, "/repo/scripts")
    sys.path.insert(0, "/repo"); sys.path.insert(0, "/repo/scripts")  # halo_grpo lives in scripts/
    os.chdir("/repo")
    open("/tmp/key.txt", "w").write(KEY + "\n")
    import halo_grpo as hg
    url = "http://127.0.0.1:8000/v1"
    try:
        assert adir, "no adapter was built"
        hg.load_adapter(url, KEY, "policy-r99", adir)
        rep["lora_load"] = "ok"
    except Exception as e:  # noqa: BLE001
        rep["lora_load"] = f"FAILED: {e!r}"[:600]
    if rep["lora_load"] == "ok":
        hg.canary(url, KEY, "Qwen/Qwen3.8-27B", "base", [])
        rep["canary_lora_differs"] = hg.canary(url, KEY, "policy-r99", "r99", ["base"])
    vtxt = open("/tmp/vllm.log").read()
    bad = [ln for ln in vtxt.splitlines() if any(w in ln for w in (
        "not in supported LoRA", "would be dropped", "Traceback", "expand_packed", "not supported for LoRA"))]
    rep["vllm_lora_warnings"] = bad[:40]
    log(f"LoRA load: {rep['lora_load']}; canary differs: {rep.get('canary_lora_differs')}; warnings: {bad[:10]}")
    save()

    # --- 4 real episodes at the GRPO rollout sheet, token ids + logprobs recorded ---
    r = subprocess.run([sys.executable, "-I", "scripts/halo_grpo.py", "--round", "1", "--trial", "--g", "2", "--run",
                        "--url", url, "--key-file", "/tmp/key.txt", "--expect-root", SFT3, "--parallel", "4"],
                       capture_output=True, text=True, timeout=1800)
    rep["episodes_rc"] = r.returncode
    rep["episodes_out"] = (r.stdout + r.stderr)[-5000:]
    log("episodes:\n" + rep["episodes_out"][-3000:])
    e = subprocess.run([sys.executable, "-I", "scripts/halo_grpo.py", "--round", "1", "--trial", "--export",
                        "--keep-no-signal"], capture_output=True, text=True)
    rep["export_out"] = (e.stdout + e.stderr)[-4000:]
    log("export:\n" + rep["export_out"])
    proc.terminate()
    try:
        proc.wait(60)
    except Exception:  # noqa: BLE001
        proc.kill()
    for src, dst in (("results/grpo-trial/rollouts-r1.jsonl", "rollouts-r1.jsonl"),
                     ("results/grpo-trial/metrics-r1.json", "metrics-r1.json"),
                     ("results/traces/grpo-trial/vllm-logprobs.sidecar", "vllm-logprobs.sidecar"),
                     ("results/halo-grpo.sqlite", "halo-grpo-preflight.sqlite")):
        if os.path.exists(src):
            shutil.copyfile(src, f"{OUT}/{dst}")
    if os.path.isdir("results/traces/grpo-trial"):
        shutil.copytree("results/traces/grpo-trial", f"{OUT}/traces", dirs_exist_ok=True)
    save()
    log("serve_and_sample done; vLLM stopped")
    return {k: v for k, v in rep.items() if k not in ("episodes_out", "packed_modules_mapping", "lora_grep")}


hold_image = modal.Image.debian_slim(python_version="3.12").env({"DEADMAN_GRACE_S": GRACE}).add_local_python_source("deadman", "train_grpo", "grpo_core")


@app.function(image=hold_image, gpu="T4", timeout=15 * 60, retries=0)
def deadman_hold():
    """LIVE switch test (DEADMAN_TEST=1): a cheap T4 container with a fake 'vLLM' process tree in its own session.
    The operator stops the laptop heartbeat; the switch must SIGKILL the tree and exit the container within
    GRACE + 60 s. If it does not, the 15-min timeout ends it and the test is a FAIL (log has no [deadman] line)."""
    import deadman
    dm = deadman.start("deadman-test")
    p = subprocess.Popen(["bash", "-c", "sleep 3600 & sleep 3600 & wait"], start_new_session=True)
    deadman.register_process_group(p.pid)
    t0 = time.time()
    while True:
        print(f"[deadman-test] holding {int(time.time() - t0)}s; grace {int(dm.grace_s)}s; STOP THE HEARTBEAT NOW",
              flush=True)
        time.sleep(30)


@app.local_entrypoint()
def main():
    import modal as _m
    b = _m.Dict.from_name("halo-heartbeat", create_if_missing=True).get("beat")
    age = None if not b else time.time() - float(b["t"])
    if age is None or age > 180:
        raise SystemExit(f"refusing: laptop heartbeat missing/stale ({age}) - start modal-serve/heartbeat.py first")
    print(f"[preflight] heartbeat fresh ({int(age)}s); DEADMAN_GRACE_S={GRACE}; DEADMAN_TEST={DEADMAN_TEST}")
    a = serve_and_sample.remote()
    print("=" * 20, "serve_and_sample", "=" * 20)
    print(json.dumps(a, indent=1)[:6000])
    # (c) the REAL trainer code on those episodes, measure only (no update, no save); require_fast=False so the
    # report says which GDN path ran instead of exiting on it
    s = train_grpo.train_round.remote(round_n=1, root="grpo-preflight", measure_only=True, require_fast=False,
                                      max_episodes=0, tito_fallback="render", max_missing_frac=1.0,
                                      deadman_grace_s=float(GRACE), max_wall_s=12 * 60)
    print("=" * 20, "trainer measure_only", "=" * 20)
    print(json.dumps(s, indent=1)[:6000])
    # keep a local copy too
    os.makedirs(f"{REPO}/results/grpo-preflight", exist_ok=True)
    json.dump({"serve": a, "trainer": s}, open(f"{REPO}/results/grpo-preflight/preflight-report.json", "w"), indent=1)
    print("PREFLIGHT REPORT saved to results/grpo-preflight/preflight-report.json")
    if DEADMAN_TEST:
        fc = deadman_hold.spawn()
        print(f"[preflight] DEADMAN TEST spawned ({fc.object_id}): when its log says 'STOP THE HEARTBEAT NOW', kill "
              f"heartbeat.py, wait GRACE+2 min, then check the app log for '[deadman] heartbeat stale' and that "
              f"`modal container list` shows 0.")
