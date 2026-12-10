#!/bin/bash
# One-off resume after round 1's upload timed out (2026-12-08): train r1 + held-out r0 (sft3 baseline) in parallel,
# check the stop rule, then continue run_grpo.sh from round 2. PAID: user approved the 6-round run.
set -u
cd /home/tracer_face/halo-comp/cart-eval
M=/home/tracer_face/Downloads/model-cartographer/.venv/bin/modal
VPY=/home/tracer_face/Downloads/model-cartographer/.venv/bin/python
KEY=/tmp/claude-1000/-home-tracer-face-Downloads-Linkedin-branding-Profile-grader/de8d4820-fd78-44d9-bf85-651f0b52a9cd/scratchpad/modal-gate-key.txt
URL=https://<your-modal-workspace>--qwen38-serve-grpo-h200-serve.us-east.modal.run/v1
G_PY="python3 -I scripts/halo_grpo.py"
log() { echo "=== [$(date +%T)] $*"; }
$VPY ../modal-serve/heartbeat.py --check >/dev/null || { log "heartbeat stale - HALT"; exit 1; }
trap '$M app stop qwen38-serve-grpo-h200 -y >/dev/null 2>&1; log "resume: server stopped (exit)"' EXIT
log "deploying trainer app"
(cd ../modal-train && $M deploy train_grpo.py) || exit 1
log "round 1: training (resume)"
(cd ../modal-train && $VPY grpo_call.py train --round-n 1 --stats-out ../cart-eval/results/grpo/stats-r1.json \
   --kw require_fast=false --kw merge=false) > results/grpo/train-r1.log 2>&1 &
TPID=$!
log "deploying server (live LoRA) for the held-out r0 test"
(cd ../modal-serve && GRPO_MODEL_DIR=/vol/qwen38-sft3 GRPO_LORA=1 $M deploy serve_grpo_h200.py) || exit 1
ok=0; for i in $(seq 1 12); do $G_PY --serve-op probe --url $URL --key-file $KEY && { ok=1; break; }; sleep 60; done
if [ $ok = 1 ]; then
  log "held-out test of r0 (sft3) while the trainer trains"
  $G_PY --heldout --tag r0 --run --url $URL --key-file $KEY --expect-root /vol/qwen38-sft3 --parallel 24 --no-record-logprobs \
    > results/grpo/heldout-r0.log 2>&1
  tail -14 results/grpo/heldout-r0.log
else log "server not ready - held-out r0 skipped for now"; fi
wait $TPID; rc=$?
tail -5 results/grpo/train-r1.log
[ $rc = 0 ] || { log "training r1 FAILED"; exit 1; }
$G_PY --round 1 --check-stop || { log "STOP RULE fired after round 1"; exit 3; }
trap - EXIT
log "continuing with round 2..6"
GRPO_APPROVED=yes LORA_MODE=live START=2 ROUNDS=6 TRAIN_KW="--kw require_fast=false --kw merge=false" bash scripts/run_grpo.sh
