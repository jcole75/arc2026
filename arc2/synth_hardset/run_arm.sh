#!/usr/bin/env bash
# Author: Claude Opus 5.5 Medium
# Date: 19-October-2026
# PURPOSE: One experiment arm on the DGX Spark (gx10-a424): LoRA fine-tune of the NVARC 4B grid model
#   on runs/<label>/train.jsonl (written by mix.py and copied over), then the ruler on the result.
#   With label "base" it only scores the untouched model. Every arm uses the same step count, rank,
#   learning rate and length, so arms differ only in data and seed. Default 120 steps of 8 rows (about
#   960 rows) without gradient checkpointing: on the GB10, 300 steps at ~45 s each took near four hours.
#   Usage (from ~/synth_hardset_run):  bash arc2/synth_hardset/run_arm.sh <label> <seed> [steps]
#   Needs env.sh (ARC2_EVAL_DIR, BASE) and two venvs: ~/arc2-venv (torch+peft) to train,
#   ~/venv (vLLM) to score.
# SRP/DRY check: Pass - trains with arc2/training/train_sft.py and scores with ruler.py; only glue here.
set -euo pipefail
cd "$HOME/synth_hardset_run"
source env.sh
LABEL="$1"; SEED="${2:-1}"; STEPS="${3:-auto}"
mkdir -p results logs ckpt
if [[ "$LABEL" == "base" ]]; then
  ~/venv/bin/python -m arc2.synth_hardset.ruler --model "$BASE" --label base --out results/base.json
  exit 0
fi
RUN="runs/$LABEL"
[[ -f "$RUN/train.jsonl" ]] || { echo "missing $RUN/train.jsonl"; exit 2; }
OUT="ckpt/${LABEL}"
if [[ "$STEPS" == "auto" ]]; then
  # every arm makes about one pass over the replay (120 steps of 8 rows) plus one pass over its
  # generated rows, so replay exposure is the same in every arm and only the added rows differ
  SYNTH=$(python3 -c "import json;print(json.load(open('$RUN/mix.json'))['synth_rows'])")
  STEPS=$(( 120 + (SYNTH + 7) / 8 ))
fi
echo "arm $LABEL seed $SEED steps $STEPS"
~/arc2-venv/bin/python -m arc2.training.train_sft \
  --output-dir "$OUT" --base-model "$BASE" \
  --train-jsonl "$RUN/train.jsonl" --val-jsonl "$RUN/val.jsonl" --no-eval \
  --max-steps "$STEPS" --lr 1e-4 --lora-rank 256 --lora-alpha 32 \
  --max-length 8192 --per-device-batch-size 1 --gradient-accumulation 8 \
  --save-steps 100000 --logging-steps 10 --seed "$SEED" --no-grad-ckpt
VAL_ARGS=()
[[ -f "$RUN/synth_val.jsonl" ]] && VAL_ARGS=(--synth-val "$RUN/synth_val.jsonl")
~/venv/bin/python -m arc2.synth_hardset.ruler --model "$BASE" --adapter "$OUT/final" \
  --label "$LABEL" --out "results/${LABEL}.json" "${VAL_ARGS[@]}"
# adapters are ~1 GB each at rank 256; the scores are kept, the weights are not
rm -rf "$OUT"/checkpoint-*
