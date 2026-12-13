#!/usr/bin/env bash
# Overnight v2 run: train, then benchmark the best checkpoint on the test
# split with beam search and render the report. Everything is logged to
# models/im2latex_v2/overnight.log.
#
#   caffeinate -i -s bash scripts/train_v2_overnight.sh            # fresh run
#   caffeinate -i -s bash scripts/train_v2_overnight.sh --resume   # continue an interrupted run
#
# caffeinate -i blocks idle sleep and -s system sleep (on AC power) for as
# long as the script runs. Keep the lid open: a closed lid still sleeps.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

RUN_DIR=models/im2latex_v2
OUT=experiments/expression_benchmark/im2latex_v2
mkdir -p "$RUN_DIR" "$OUT"
LOG="$RUN_DIR/overnight.log"

echo "=== $(date) training (args: ${*:-none}) ===" | tee -a "$LOG"
python -m src.training.train_im2latex --config configs/im2latex_v2.yaml "$@" 2>&1 | tee -a "$LOG"

echo "=== $(date) test benchmark, beam 5 ===" | tee -a "$LOG"
python -m src.evaluation.expression_benchmark \
    --transformer-run "$RUN_DIR" --manifest data/processed/expressions/manifest_v2.jsonl \
    --beam 5 --device mps --out "$OUT" 2>&1 | tee -a "$LOG"
python -m src.evaluation.benchmark_report --summary "$OUT/test_summary.json" --out "$OUT/report.md" 2>&1 | tee -a "$LOG"

echo "=== $(date) done: $OUT/report.md ===" | tee -a "$LOG"
