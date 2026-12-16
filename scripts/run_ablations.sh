#!/usr/bin/env bash
# Train every config in configs/<model>/ (baseline + ablations), for each seed.
#
# Usage:
#   bash scripts/run_ablations.sh yolo
#   SEEDS="42 43 44" bash scripts/run_ablations.sh rtdetr
set -euo pipefail

MODEL="${1:?usage: run_ablations.sh <yolo|rtdetr>}"
SEEDS="${SEEDS:-42}"

for cfg in configs/"${MODEL}"/*.yaml; do
  for seed in ${SEEDS}; do
    echo "=== ${MODEL} | ${cfg} | seed ${seed} ==="
    python src/train.py --model "${MODEL}" --config "${cfg}" --seed "${seed}"
  done
done