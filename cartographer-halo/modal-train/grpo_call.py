"""Call the DEPLOYED GRPO trainer (modal deploy train_grpo.py) with spawn + get.

Why not `modal run`: an ephemeral app dies with its local client (2026-12-07 judge-sim lost its results that way).
A spawned call on a deployed app keeps running if this script dies; re-running the same command re-attaches to the
saved call id instead of starting a second round (the trainer is idempotent anyway: DONE markers).

  python grpo_call.py train --round-n 1 --stats-out ../cart-eval/results/grpo/stats-r1.json
  python grpo_call.py train --round-n 1 --root grpo-trial --kw max_episodes=8 --kw measure_only=true ...
"""

import argparse
import json
import os
import sys
import time

import modal

APP, FN = "qwen38-grpo-train", "train_round"


def parse_kw(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--round-n", type=int, required=True)
    ap.add_argument("--root", default="grpo")
    ap.add_argument("--kw", action="append", help="extra train_round keyword, e.g. lr=2e-5")
    ap.add_argument("--stats-out", required=True)
    ap.add_argument("--timeout-h", type=float, default=2.5)  # trainer timeout is 2 h
    a = ap.parse_args()
    kw = {"round_n": a.round_n, "root": a.root, **parse_kw(a.kw)}
    id_file = a.stats_out + ".callid"
    fn = modal.Function.from_name(APP, FN)
    if os.path.exists(id_file):
        cid = open(id_file).read().strip()
        fc = modal.FunctionCall.from_id(cid)
        print(f"[grpo-call] re-attached to {cid}", flush=True)
    else:
        fc = fn.spawn(**kw)
        open(id_file, "w").write(fc.object_id)
        print(f"[grpo-call] spawned {fc.object_id} with {kw}", flush=True)
    t0 = time.time()
    while True:
        try:
            res = fc.get(timeout=60)
            break
        except TimeoutError:
            el = time.time() - t0
            print(f"[grpo-call] waiting {int(el)}s", flush=True)
            if el > a.timeout_h * 3600:
                print("[grpo-call] TIMEOUT - cancelling the call", flush=True)
                fc.cancel()
                sys.exit(2)
        except Exception as e:  # noqa: BLE001 - the remote function failed (SystemExit guard, crash)
            print(f"[grpo-call] REMOTE FAILED: {e!r}", flush=True)
            os.remove(id_file)
            sys.exit(1)
    os.makedirs(os.path.dirname(os.path.abspath(a.stats_out)), exist_ok=True)
    json.dump(res, open(a.stats_out, "w"), indent=1)
    os.remove(id_file)
    print(f"[grpo-call] done in {int(time.time() - t0)}s -> {a.stats_out}", flush=True)
    print(json.dumps({k: res.get(k) for k in ("episodes", "steps_taken", "mean_abs_logp_diff", "max_grad_norm",
                                              "clip_frac", "tis_truncated_frac", "peak_vram_gb", "train_wall_s")}))


if __name__ == "__main__":
    main()
