#!/bin/bash
# Round 3 driver: try 0 on all 152 repos, then tries 1-3 ONLY on repos still unsolved (user rule 2026-12-07).
cd /home/tracer_face/halo-comp/cart-eval
URL=https://<your-modal-workspace>--qwen38-serve-sft2-h200-serve.us-east.modal.run/v1
KEY=/tmp/claude-1000/-home-tracer-face-Downloads-Linkedin-branding-Profile-grader/de8d4820-fd78-44d9-bf85-651f0b52a9cd/scratchpad/modal-gate-key.txt
for t in 0 1 2 3; do
  echo "=== try $t start $(date +%T)"
  python3 -I scripts/halo_round3.py --run --try $t --parallel 24 --url $URL --key-file $KEY || { echo "try $t FAILED rc=$?"; exit 1; }
  echo "=== try $t done $(date +%T)"
done
echo "=== ALL TRIES DONE $(date +%T)"
