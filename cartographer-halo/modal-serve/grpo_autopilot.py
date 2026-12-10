"""GRPO autopilot (2026-12-08): runs the round driver ON MODAL (a small CPU container), so the laptop can be off.

Takes over after round 2's training was spawned from the laptop. Steps (same rules as run_grpo.sh):
  1. wait for /vol/grpo/r2/DONE (round-2 training finishing on its own), stop-rule check
  2. round 3: server boots/serves policy-r2 (SERVE_LORAS), canary, rollouts, export -> /vol/grpo/rollouts-r3.jsonl,
     training r3 spawned on the deployed trainer, held-out test of r2 on the server meanwhile, stop-rule check
  3. final: policy-r3 loaded, canary, held-out test of r3, report
The driver writes the dead-man heartbeat itself every 60 s: if THIS container dies, the GPUs stop by themselves.
State (DB, traces, logs) is copied to /vol/grpo-pilot/results after every step.

  modal run --detach grpo_autopilot.py
"""

import modal

REPO = "/home/tracer_face/halo-comp/cart-eval"
app = modal.App("halo-grpo-autopilot")
vol = modal.Volume.from_name("qwen38-weights")
KEY_FILE = ("/tmp/claude-1000/-home-tracer-face-Downloads-Linkedin-branding-Profile-grader/"
            "de8d4820-fd78-44d9-bf85-651f0b52a9cd/scratchpad/modal-gate-key.txt")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pytest")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(f"{REPO}/cartographer", "/repo/cartographer", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/scripts", "/repo/scripts", copy=True, ignore=["**/__pycache__/**"])
    .add_local_dir(f"{REPO}/settings", "/repo/settings", copy=True)
    .add_local_file(f"{REPO}/pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(f"{REPO}/results/halo-map/exam-manifest.json", "/repo/results/halo-map/exam-manifest.json", copy=True)
)
# the key file exists only on the laptop: read it there (deploy/run time), never inside the container
secret = modal.Secret.from_dict({"GATE_KEY": open(KEY_FILE).readline().strip()} if modal.is_local() else {})

URL = "https://<your-modal-workspace>--qwen38-serve-grpo-h200-serve.us-east.modal.run/v1"
TRAIN_KW = dict(require_fast=False, merge=False, lr=8e-5, minibatches=8)


@app.function(image=image, volumes={"/vol": vol}, secrets=[secret], cpu=8, memory=16384, timeout=6 * 3600,  # hard cap: the whole autopilot ends by itself after 6 h
              retries=0)
def pilot(rounds: str = "3", final_round: int = 3, selftest: bool = False, soft_canary: str = "", seed_from: str = "seed"):
    import json
    import os
    import shutil
    import subprocess
    import tarfile
    import threading
    import time

    os.chdir("/repo")
    t0 = time.time()
    open("/tmp/key.txt", "w").write(os.environ["GATE_KEY"])
    log_f = open("/tmp/pilot.log", "a")

    def log(msg):
        line = f"=== [{time.strftime('%H:%M:%S')} +{int(time.time() - t0)}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    # ---- heartbeat: this container IS the supervisor now ----
    hb = modal.Dict.from_name("halo-heartbeat")
    stop_hb = threading.Event()

    def beat():
        while not stop_hb.is_set():
            try:
                hb["beat"] = {"t": time.time(), "run": "grpo-autopilot"}
            except Exception as e:  # noqa: BLE001
                print(f"heartbeat write failed: {e!r}", flush=True)
            stop_hb.wait(60)
    if not selftest:  # a self-test must not touch the live heartbeat
        threading.Thread(target=beat, daemon=True).start()

    # ---- seed state from the laptop upload ----
    vol.reload()
    seed = "/vol/grpo-pilot/seed" if seed_from == "seed" else "/vol/grpo-pilot/results"
    os.makedirs("results/grpo", exist_ok=True)
    with tarfile.open(f"{seed}/state.tgz") as tf:
        tf.extractall("/repo")
    log(f"seeded state: {sorted(os.listdir('results/grpo'))[:12]}")

    def save():
        out = "/vol/grpo-pilot/results"
        os.makedirs(out, exist_ok=True)
        with tarfile.open(f"{out}/state.tgz.tmp", "w:gz") as tf:
            tf.add("results", arcname="results")
        os.replace(f"{out}/state.tgz.tmp", f"{out}/state.tgz")
        shutil.copyfile("/tmp/pilot.log", f"{out}/pilot.log")
        vol.commit()

    def sh(args, logfile=None):
        cmd = ["python3", "-I", "scripts/halo_grpo.py", *args]
        if logfile:
            with open(logfile, "a") as fh:
                return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        return subprocess.run(cmd).returncode

    def serve_loras(*entries):
        vol.reload()
        with open("/vol/grpo/SERVE_LORAS", "w") as fh:
            fh.write("".join(e + "\n" for e in entries))
        vol.commit()

    def ready(model):
        for i in range(15):
            if sh(["--serve-op", "probe", "--url", URL, "--key-file", "/tmp/key.txt", "--model", model]) == 0:
                return True
            log(f"probe {i} failed; retry in 60 s")
            time.sleep(60)
        return False

    def put_policy(p):
        model, path = f"policy-r{p}", f"/vol/grpo/r{p}"
        serve_loras(f"{model}={path}")
        if not ready(model):
            # the server may be up WITHOUT the adapter (booted before SERVE_LORAS changed): load it live
            sh(["--serve-op", "load", "--url", URL, "--key-file", "/tmp/key.txt", "--lora-name", model,
                "--lora-path", path])
            if not ready(model):
                return None
        return model

    def wait_done(n, limit_s=3 * 3600):
        t = time.time()
        while time.time() - t < limit_s:
            try:
                vol.reload()
            except Exception:  # noqa: BLE001
                pass
            if os.path.exists(f"/vol/grpo/r{n}/DONE"):
                shutil.copyfile(f"/vol/grpo/r{n}/stats.json", f"results/grpo/stats-r{n}.json")
                return True
            time.sleep(60)
        return False

    if selftest:  # free-ish CPU check of everything except GPU work
        rc1 = sh(["--selftest"])
        rc2 = sh(["--round", "3", "--dry"])
        rc3 = sh(["--round", "1", "--check-stop"])
        fn = modal.Function.from_name("qwen38-grpo-train", "train_round")
        log(f"SELFTEST selftest={rc1} dry={rc2} check-stop-r1={rc3} trainer-lookup={fn is not None} "
            f"r1-on-volume={os.path.exists('/vol/grpo/r1/DONE')} serve_loras={open('/vol/grpo/SERVE_LORAS').read()!r}")
        return "selftest"

    for k in range(1, final_round + 1):
        if os.path.exists(f"/vol/grpo/r{k}/stats.json"):
            shutil.copyfile(f"/vol/grpo/r{k}/stats.json", f"results/grpo/stats-r{k}.json")

    try:
        trainer = modal.Function.from_name("qwen38-grpo-train", "train_round")
        for n in [int(x) for x in rounds.split(",") if x.strip()]:
            p = n - 1
            log(f"waiting for r{p} training to finish (/vol/grpo/r{p}/DONE)")
            if not wait_done(p):
                log(f"r{p} never finished - HALT")
                return "halt: no r%d" % p
            if sh(["--round", str(p), "--check-stop"]) != 0:
                log(f"STOP RULE after round {p}")
                return "stop rule r%d" % p
            model = put_policy(p)
            if not model:
                log("server not ready - HALT")
                return "halt: server"
            diff = "r0" if p < 2 else f"r0,r{p - 1}"
            if sh(["--serve-op", "canary", "--url", URL, "--key-file", "/tmp/key.txt", "--model", model,
                   "--tag", f"r{p}", "--differ-from", diff]) != 0:
                if str(p) in soft_canary.split(","):  # small-but-real update: greedy tokens equal, logprobs moved
                    log(f"canary r{p}: same greedy tokens (small update) - continuing (soft_canary)")
                else:
                    log(f"CANARY FAILED for r{p} - HALT")
                    return "canary r%d" % p
            # held-out test of r{p} SIMULTANEOUSLY with round n's rollouts (user 2026-12-08): if r{p} scores below
            # sft3, round n is stopped early instead of paying for it
            log(f"round {n}: rollouts on r{p} + held-out test of r{p} at the same time")
            ho = subprocess.Popen(["python3", "-I", "scripts/halo_grpo.py", "--heldout", "--tag", f"r{p}", "--run",
                                   "--url", URL, "--key-file", "/tmp/key.txt", "--expect-root", f"/vol/grpo/r{p}",
                                   "--parallel", "16", "--no-record-logprobs", "--model", model],
                                  stdout=open(f"results/grpo/heldout-r{p}.log", "a"), stderr=subprocess.STDOUT)
            ro = subprocess.Popen(["python3", "-I", "scripts/halo_grpo.py", "--round", str(n), "--run", "--url", URL,
                                   "--key-file", "/tmp/key.txt", "--expect-root", f"/vol/grpo/r{p}", "--k", "32",
                                   "--g", "8", "--parallel", "24", "--min-mixed", "0", "--model", model],
                                  stdout=open(f"results/grpo/rollouts-r{n}.log", "a"), stderr=subprocess.STDOUT)
            checked = False
            while ro.poll() is None or ho.poll() is None:
                if not checked and ho.poll() is not None:
                    checked = True
                    rep = subprocess.run(["python3", "-I", "scripts/halo_grpo.py", "--heldout", "--report"],
                                         capture_output=True, text=True).stdout
                    log("held-out report:\n" + rep[-900:])
                    if sh(["--round", str(p), "--check-stop"]) != 0:
                        log(f"r{p} held-out below sft3 -> stopping round {n} early")
                        if ro.poll() is None:
                            ro.terminate()
                            ro.wait(60)
                        save()
                        return "stopped: r%d below sft3" % p
                    save()
                time.sleep(30)
            save()
            if ro.returncode != 0:
                log("rollouts FAILED - HALT")
                return "rollouts r%d" % n
            if sh(["--round", str(n), "--export"]) != 0:
                log("export FAILED - HALT")
                return "export r%d" % n
            vol.reload()
            shutil.copyfile(f"results/grpo/rollouts-r{n}.jsonl", f"/vol/grpo/rollouts-r{n}.jsonl")
            vol.commit()
            log(f"round {n}: training spawned ({TRAIN_KW}); server idles (scales to zero) meanwhile")
            fc = trainer.spawn(round_n=n, root="grpo", **TRAIN_KW)
            save()
            try:
                st = fc.get(timeout=3 * 3600)
                json.dump(st, open(f"results/grpo/stats-r{n}.json", "w"), indent=1)
                log(f"round {n} trained: steps {st.get('steps_taken')} max grad {st.get('max_grad_norm')}")
            except Exception as e:  # noqa: BLE001
                log(f"training r{n} FAILED: {e!r}")
                save()
                return "train r%d" % n
            save()
        # ---- final held-out of the last policy ----
        f = final_round
        if sh(["--round", str(f), "--check-stop"]) != 0:
            log(f"STOP RULE after round {f}")
            save()
            return "stop rule r%d" % f
        model = put_policy(f)
        if not model:
            return "halt: server (final)"
        if sh(["--serve-op", "canary", "--url", URL, "--key-file", "/tmp/key.txt", "--model", model, "--tag",
               f"r{f}", "--differ-from", f"r0,r{f - 1}"]) != 0:
            if str(f) in soft_canary.split(","):
                log(f"canary r{f}: same greedy tokens (small update) - continuing (soft_canary)")
            else:
                log(f"CANARY FAILED for r{f} - HALT")
                save()
                return "canary r%d" % f
        log(f"final held-out test of r{f}")
        sh(["--heldout", "--tag", f"r{f}", "--run", "--url", URL, "--key-file", "/tmp/key.txt", "--expect-root",
            f"/vol/grpo/r{f}", "--parallel", "24", "--no-record-logprobs", "--model", model],
           logfile=f"results/grpo/heldout-r{f}.log")
        subprocess.run(["python3", "-I", "scripts/halo_grpo.py", "--heldout", "--report"],
                       stdout=open("results/grpo/heldout-report.txt", "w"), stderr=subprocess.STDOUT)
        print(open("results/grpo/heldout-report.txt").read(), flush=True)
        log("ALL DONE")
        return "done"
    finally:
        save()
        stop_hb.set()


@app.function(image=image, volumes={"/vol": vol}, secrets=[secret], cpu=8, memory=16384, timeout=3 * 3600,  # hard cap 3 h
              retries=0)
def fresh(tags: str = "r0,r3", parallel: int = 16):
    """FRESH 200-repo test (user 2026-12-09): sft3 (r0) and policy-r3 side by side on the never-seen set, one server."""
    import os
    import shutil
    import subprocess
    import tarfile
    import threading
    import time

    os.chdir("/repo")
    t0 = time.time()
    open("/tmp/key.txt", "w").write(os.environ["GATE_KEY"])

    def log(msg):
        line = f"=== [{time.strftime('%H:%M:%S')} +{int(time.time() - t0)}s] {msg}"
        print(line, flush=True)
        with open("/tmp/pilot.log", "a") as fh:
            fh.write(line + "\n")

    hb = modal.Dict.from_name("halo-heartbeat")
    stop_hb = threading.Event()

    def beat():
        while not stop_hb.is_set():
            try:
                hb["beat"] = {"t": time.time(), "run": "grpo-fresh"}
            except Exception as e:  # noqa: BLE001
                print(f"heartbeat write failed: {e!r}", flush=True)
            stop_hb.wait(60)
    threading.Thread(target=beat, daemon=True).start()

    vol.reload()
    with tarfile.open("/vol/grpo-pilot/results/state.tgz") as tf:
        tf.extractall("/repo")
    log("seeded state from /vol/grpo-pilot/results")

    def save():
        out = "/vol/grpo-pilot/fresh"
        os.makedirs(out, exist_ok=True)
        with tarfile.open(f"{out}/state.tgz.tmp", "w:gz") as tf:
            tf.add("results", arcname="results")
        os.replace(f"{out}/state.tgz.tmp", f"{out}/state.tgz")
        shutil.copyfile("/tmp/pilot.log", f"{out}/pilot.log")
        vol.commit()

    def g(args):
        return subprocess.run(["python3", "-I", "scripts/halo_grpo.py", *args]).returncode

    def ready(model):
        for i in range(15):
            if g(["--serve-op", "probe", "--url", URL, "--key-file", "/tmp/key.txt", *(["--model", model] if model else [])]) == 0:
                return True
            log(f"probe {model or 'base'} {i} failed; retry in 60 s")
            time.sleep(60)
        return False

    try:
        want = [t for t in tags.split(",") if t]
        loras = [f"policy-{t}=/vol/grpo/{t}" for t in want if t != "r0"]
        vol.reload()
        with open("/vol/grpo/SERVE_LORAS", "w") as fh:
            fh.write("".join(e + "\n" for e in loras))
        vol.commit()
        procs = []
        for t in want:
            model = None if t == "r0" else f"policy-{t}"
            if not ready(model):
                if model:
                    g(["--serve-op", "load", "--url", URL, "--key-file", "/tmp/key.txt", "--lora-name", model,
                       "--lora-path", f"/vol/grpo/{t}"])
                if not ready(model):
                    log(f"server not ready for {t} - HALT")
                    return "halt: server"
            root = "/vol/qwen38-sft3" if t == "r0" else f"/vol/grpo/{t}"
            args = ["python3", "-I", "scripts/halo_grpo.py", "--heldout", "--fresh", "--tag", t, "--run", "--url", URL,
                    "--key-file", "/tmp/key.txt", "--expect-root", root, "--parallel", str(parallel),
                    "--no-record-logprobs", *(["--model", model] if model else [])]
            procs.append(subprocess.Popen(args, stdout=open(f"results/grpo/fresh-{t}.log", "a"),
                                          stderr=subprocess.STDOUT))
            log(f"fresh test of {t} started")
        last = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(30)
            if time.time() - last > 600:
                save()
                last = time.time()
        rep = subprocess.run(["python3", "-I", "scripts/halo_grpo.py", "--heldout", "--fresh", "--report"],
                             capture_output=True, text=True).stdout
        open("results/grpo/fresh-report.txt", "w").write(rep)
        print(rep, flush=True)
        log(f"ALL DONE rc={[p.returncode for p in procs]}")
        return "done"
    finally:
        save()
        stop_hb.set()


@app.function(image=image, volumes={"/vol": vol}, secrets=[secret], cpu=8, memory=16384, timeout=7 * 3600,  # hard cap 7 h
              retries=0)
def exam(label: str, url: str, plan: str, loras: str = ""):
    """Official 200-item exam arms on our own servers (user 2026-12-09). plan = JSON list of phases; each phase is a list
    of runs {tag, name, sheet, seed, root, parallel} started together; the next phase starts when the phase ends."""
    import json
    import os
    import shutil
    import subprocess
    import tarfile
    import threading
    import time

    os.chdir("/repo")
    t0 = time.time()
    open("/tmp/key.txt", "w").write(os.environ["GATE_KEY"])
    out = f"/vol/grpo-pilot/exam-{label}"

    def log(msg):
        line = f"=== [{time.strftime('%H:%M:%S')} +{int(time.time() - t0)}s] {msg}"
        print(line, flush=True)
        with open("/tmp/pilot.log", "a") as fh:
            fh.write(line + "\n")

    hb = modal.Dict.from_name("halo-heartbeat")
    stop_hb = threading.Event()

    def beat():
        while not stop_hb.is_set():
            try:
                hb["beat"] = {"t": time.time(), "run": f"exam-{label}"}
            except Exception as e:  # noqa: BLE001
                print(f"heartbeat write failed: {e!r}", flush=True)
            stop_hb.wait(60)
    threading.Thread(target=beat, daemon=True).start()

    vol.reload()
    os.makedirs("results", exist_ok=True)
    if os.path.exists(f"{out}/state.tgz"):  # resume: graded episodes are never re-run
        with tarfile.open(f"{out}/state.tgz") as tf:
            tf.extractall("/repo")
        log(f"resumed state from {out}")

    def save():
        os.makedirs(out, exist_ok=True)
        with tarfile.open(f"{out}/state.tgz.tmp", "w:gz") as tf:
            for f in os.listdir("results"):
                if f.startswith("halo-eval-") or f.startswith("exam-"):
                    tf.add(f"results/{f}", arcname=f"results/{f}")
            if os.path.isdir("results/traces"):
                tf.add("results/traces", arcname="results/traces")
        os.replace(f"{out}/state.tgz.tmp", f"{out}/state.tgz")
        shutil.copyfile("/tmp/pilot.log", f"{out}/pilot.log")
        vol.commit()

    try:
        if loras:
            with open("/vol/grpo/SERVE_LORAS", "w") as fh:
                fh.write("".join(e + "\n" for e in loras.split(",") if e))
            vol.commit()
        import urllib.request
        for k in range(40):  # warm-up: the first request boots the GPU server (cold start ~5-15 min)
            try:
                req = urllib.request.Request(url.rstrip("/") + "/models",
                                             headers={"Authorization": f"Bearer {os.environ['GATE_KEY']}"})
                with urllib.request.urlopen(req, timeout=600) as rr:
                    log(f"server up: {[(m['id'], m.get('root')) for m in json.load(rr)['data']]}")
                break
            except Exception as e:  # noqa: BLE001
                log(f"server not up yet ({e!r}); retry in 30 s")
                time.sleep(30)
        else:
            log("server never came up - HALT")
            return "halt: server"
        for i, phase in enumerate(json.loads(plan)):
            procs = []
            for r in phase:
                args = ["python3", "-I", "scripts/halo_exam_modal.py", "--url", url, "--key-file", "/tmp/key.txt",
                        "--served-name", r["name"], "--sheet", r["sheet"], "--seed", str(r["seed"]), "--tag", r["tag"],
                        "--expect-root", r["root"], "--parallel", str(r["parallel"]), *(["--rerun-api-errors"] if r.get("rerun_api_errors") else [])]
                p = subprocess.Popen(args, stdout=open(f"results/exam-{r['tag']}.log", "a"), stderr=subprocess.STDOUT)
                procs.append((r["tag"], p))
                log(f"phase {i} {r['tag']} started ({r['name']}, {r['sheet']}, seed {r['seed']})")
            last = time.time()
            while any(p.poll() is None for _, p in procs):
                time.sleep(30)
                if time.time() - last > 600:
                    save()
                    last = time.time()
            log(f"phase {i} done rc={[(t, p.returncode) for t, p in procs]}")
            save()
        rep = ""
        for phase in json.loads(plan):
            for r in phase:
                rep += f"\n##### {r['tag']}\n" + subprocess.run(
                    ["python3", "-I", "scripts/halo_exam_modal.py", "--report", "--tag", r["tag"]],
                    capture_output=True, text=True).stdout
        open(f"results/exam-report-{label}.txt", "w").write(rep)
        print(rep, flush=True)
        log("ALL DONE")
        return "done"
    finally:
        save()
        stop_hb.set()


@app.local_entrypoint()
def main(rounds: str = "3", final_round: int = 3, selftest: bool = False):
    print(pilot.remote(rounds, final_round, selftest))
