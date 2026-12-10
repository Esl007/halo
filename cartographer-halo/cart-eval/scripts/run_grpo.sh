#!/bin/bash
# GRPO round driver. PAID: never run without the user's explicit go-ahead (GRPO_APPROVED=yes is the gate).
#
#   GRPO_APPROVED=yes ROUNDS=6 scripts/run_grpo.sh            # rounds START..ROUNDS (default 1..6), merge path
#   GRPO_APPROVED=yes LORA_MODE=live ...                       # only after grpo_preflight.py passed the LoRA checks
#
# Per round n (policy r(n-1) serves; r0 = sft3):
#   1. server on r(n-1): merge path = stop app, drain, redeploy on /vol/grpo/merged-r(n-1); live path = (re)load adapter
#   2. probe (/health + timed generation) and canary (must differ from sft3 and from the previous round)
#   3. rollouts K x G (halo_grpo.py --round n --run), graded live, vLLM token ids + logprobs recorded
#   4. export (advantages, metrics-r<n>.json), upload to the volume
#   5. held-out test of r(n-1) on the SAME server in the background while the trainer trains (every HELDOUT_EVERY)
#   6. train (grpo_call.py -> deployed train_grpo.train_round; spawn+get, idempotent), stats-r<n>.json saved locally
#   7. stop rules (halo_grpo.py --check-stop): mismatch / grad norm > 3x round 1, or held-out below sft3 -> HALT
# The EXIT trap stops the serve app and lists containers, on success AND on failure.
# Dead-man switch: modal-serve/heartbeat.py must already be running as a plain background child of the Claude session
# (NOT started here, no setsid/nohup). Every GPU container exits by itself DEADMAN_GRACE_S (default 900) after the
# beats stop; this script refuses to start, and stops between steps, if the heartbeat is not fresh.
set -u
[ "${GRPO_APPROVED:-}" = "yes" ] || { echo "refusing: set GRPO_APPROVED=yes only after the user approved this paid run"; exit 1; }
cd /home/tracer_face/halo-comp/cart-eval
M=/home/tracer_face/Downloads/model-cartographer/.venv/bin/modal
VPY=/home/tracer_face/Downloads/model-cartographer/.venv/bin/python
KEY=${KEY:-/tmp/claude-1000/-home-tracer-face-Downloads-Linkedin-branding-Profile-grader/de8d4820-fd78-44d9-bf85-651f0b52a9cd/scratchpad/modal-gate-key.txt}
SERVE_APP=qwen38-serve-grpo-h200
URL=${URL:-https://<your-modal-workspace>--qwen38-serve-grpo-h200-serve.us-east.modal.run/v1}
START=${START:-1}; ROUNDS=${ROUNDS:-6}; K=${K:-32}; G=${G:-8}; PARALLEL=${PARALLEL:-24}
HELDOUT_EVERY=${HELDOUT_EVERY:-2}; MIN_MIXED=${MIN_MIXED:-0}; LORA_MODE=${LORA_MODE:-merge}
TRAIN_KW=${TRAIN_KW:-}   # e.g. "--kw lr=2e-5 --kw minibatches=4"
G_PY="python3 -I scripts/halo_grpo.py"
mkdir -p results/grpo
log() { echo "=== [$(date +%T)] $*"; }
hb_check() { $VPY ../modal-serve/heartbeat.py --check >/dev/null || { log "laptop heartbeat missing/stale - HALT (start modal-serve/heartbeat.py)"; exit 1; }; }

cleanup() {
  log "cleanup: stopping $SERVE_APP"
  $M app stop $SERVE_APP -y >/dev/null 2>&1 || true
  sleep 20
  $M container list 2>&1 | tail -n +1
}
trap cleanup EXIT

set_serve_loras() {  # boot-time adapter list for the server (a preempted/restarted container reloads it itself)
  printf "%s\n" "$@" > results/grpo/SERVE_LORAS
  timeout 300 $M volume put qwen38-weights results/grpo/SERVE_LORAS /grpo/SERVE_LORAS --force >/dev/null || log "SERVE_LORAS upload failed"
}

serve_dir() { [ "$1" -eq 0 ] && echo /vol/qwen38-sft3 || echo /vol/grpo/merged-r$1; }

deploy_server() {  # $1 = weights dir (merge path) ; live path deploys sft3 with LoRA once
  log "deploying $SERVE_APP on $1 (LORA_MODE=$LORA_MODE)"
  $M app stop $SERVE_APP -y >/dev/null 2>&1 || true
  sleep 120   # drain: queued inputs of the old version must not reach the new one (2026-12-06 zombie queue)
  if [ "$LORA_MODE" = live ]; then
    (cd ../modal-serve && GRPO_MODEL_DIR=/vol/qwen38-sft3 GRPO_LORA=1 $M deploy serve_grpo_h200.py) || return 1
  else
    (cd ../modal-serve && GRPO_MODEL_DIR=$1 $M deploy serve_grpo_h200.py) || return 1
  fi
}

wait_ready() {  # first request boots the container; probe until a real timed generation works (max ~30 min)
  for i in $(seq 1 12); do
    $G_PY --serve-op probe --url $URL --key-file $KEY ${1:+--model $1} && return 0
    log "probe $i failed; retrying in 60 s"; sleep 60
  done
  return 1
}

$VPY -c "import modal" || exit 1
hb_check
log "deploying trainer app"
(cd ../modal-train && $M deploy train_grpo.py) || { log "trainer deploy FAILED"; exit 1; }
[ "$LORA_MODE" = live ] && { deploy_server /vol/qwen38-sft3 || exit 1; }

for n in $(seq $START $ROUNDS); do
  hb_check
  p=$((n-1)); DIR=$(serve_dir $p); MODEL=""; ROOT_EXPECT=$DIR
  if [ "$LORA_MODE" = live ]; then
    wait_ready || { log "server not ready"; exit 1; }
    if [ $p -ge 1 ]; then
      MODEL=policy-r$p; ROOT_EXPECT=/vol/grpo/r$p
      $G_PY --serve-op load --url $URL --key-file $KEY --lora-name $MODEL --lora-path /vol/grpo/r$p || true
      set_serve_loras "$MODEL=/vol/grpo/r$p"
      [ $p -ge 2 ] && { $G_PY --serve-op unload --url $URL --key-file $KEY --lora-name policy-r$((p-1)) || true; }
    fi
  else
    deploy_server $DIR || { log "deploy FAILED"; exit 1; }
  fi
  wait_ready $MODEL || { log "server not ready"; exit 1; }
  DIFF=""; [ $p -ge 1 ] && DIFF="r0"; [ $p -ge 2 ] && DIFF="r0,r$((p-1))"
  if ! $G_PY --serve-op canary --url $URL --key-file $KEY ${MODEL:+--model $MODEL} --tag r$p --differ-from "$DIFF"; then
    # CANARY_SOFT_P: a policy KNOWN to sit within noise of its predecessor (r1: lr 2e-5 x 4 steps, 2026-12-08)
    if [ "${CANARY_SOFT_P:-}" = "$p" ]; then log "canary r$p within noise of $DIFF (known tiny update) - continuing";
    else log "CANARY FAILED for r$p - the server is not serving the new policy; HALT"; exit 1; fi
  fi

  log "round $n: rollouts on r$p"
  $G_PY --round $n --run --url $URL --key-file $KEY --expect-root $ROOT_EXPECT --k $K --g $G --parallel $PARALLEL \
    --min-mixed $MIN_MIXED ${MODEL:+--model $MODEL} || { log "rollouts FAILED"; exit 1; }
  $G_PY --round $n --export || { log "export FAILED"; exit 1; }
  gzip -1 -c results/grpo/rollouts-r$n.jsonl > results/grpo/rollouts-r$n.jsonl.gz || exit 1
  up=0; for i in 1 2 3; do  # slow home uplink: gzipped (~3x smaller), bounded, retried
    timeout 1500 $M volume put qwen38-weights results/grpo/rollouts-r$n.jsonl.gz /grpo/rollouts-r$n.jsonl.gz --force && { up=1; break; }
    log "upload attempt $i failed; retrying"; done
  [ $up = 1 ] || { log "upload FAILED"; exit 1; }

  HPID=""
  if [ $((p % HELDOUT_EVERY)) -eq 0 ]; then
    log "held-out test of r$p in the background (same server, while the trainer trains)"
    $G_PY --heldout --tag r$p --run --url $URL --key-file $KEY --expect-root $ROOT_EXPECT --parallel $PARALLEL --no-record-logprobs \
      ${MODEL:+--model $MODEL} > results/grpo/heldout-r$p.log 2>&1 &
    HPID=$!
  fi

  hb_check
  log "round $n: training"
  (cd ../modal-train && $VPY grpo_call.py train --round-n $n --stats-out ../cart-eval/results/grpo/stats-r$n.json $TRAIN_KW) \
    || { log "training FAILED (last good policy stays r$p)"; [ -n "$HPID" ] && wait $HPID; exit 1; }
  [ -n "$HPID" ] && { wait $HPID; tail -14 results/grpo/heldout-r$p.log; }
  $G_PY --round $n --check-stop || { log "STOP RULE fired after round $n"; exit 3; }
done

log "final policy r$ROUNDS: held-out test"
if [ "$LORA_MODE" = live ]; then
  MODEL=policy-r$ROUNDS; ROOT_EXPECT=/vol/grpo/r$ROUNDS
  $G_PY --serve-op load --url $URL --key-file $KEY --lora-name $MODEL --lora-path $ROOT_EXPECT || true
  set_serve_loras "$MODEL=$ROOT_EXPECT"
else
  MODEL=""; ROOT_EXPECT=$(serve_dir $ROUNDS); deploy_server $ROOT_EXPECT || exit 1
fi
wait_ready $MODEL || exit 1
$G_PY --serve-op canary --url $URL --key-file $KEY ${MODEL:+--model $MODEL} --tag r$ROUNDS --differ-from "r0,r$((ROUNDS-1))" || exit 1
$G_PY --heldout --tag r$ROUNDS --run --url $URL --key-file $KEY --expect-root $ROOT_EXPECT --parallel $PARALLEL --no-record-logprobs ${MODEL:+--model $MODEL}
$G_PY --heldout --report
log "ALL ROUNDS DONE"
