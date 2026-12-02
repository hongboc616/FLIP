#!/usr/bin/env bash
set -euo pipefail

LOG="results/sanity_check_lipmip_width.jsonl"
SEED=1
WIDTHS=(6 8 10 12 14 16 18 20)

mkdir -p "$(dirname "$LOG")"
: > "$LOG"

for width in "${WIDTHS[@]}"; do
  echo "========================================"
  echo "Running width=${width}, seed=${SEED}"
  echo "========================================"

  python scripts/sanity_check_LipMIP.py \
    --width "$width" \
    --seed "$SEED" \
    --log-path "$LOG"
done

echo "Done. Results written to: $LOG"