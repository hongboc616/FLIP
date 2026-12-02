#!/usr/bin/env bash
set -euo pipefail

LOG="results/sanity_check_lipmip_depth.jsonl"
SEED=0
DEPTHS=(2 3 4 5 6 7)

mkdir -p "$(dirname "$LOG")"
: > "$LOG"

for depth in "${DEPTHS[@]}"; do
  echo "========================================"
  echo "Running depth=${depth}, seed=${SEED}"
  echo "========================================"

  python scripts/sanity_check_LipMIP.py \
    --depth "$depth" \
    --width 10 \
    --seed "$SEED" \
    --log-path "$LOG"
done

echo "Done. Results written to: $LOG"