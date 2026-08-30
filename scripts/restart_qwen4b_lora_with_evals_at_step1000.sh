#!/usr/bin/env bash
set -euo pipefail

BASE=/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b
RUN_ROOT="$BASE/runs/qwen3_4b_93k_lora_r64_a128_lr4e6_constant_to150k_20260814"
TARGET="$RUN_ROOT/checkpoints/checkpoint-1000"
TRAIN_SESSION=qwen4b_93k_lora_hf
WATCH_SESSION=qwen4b_add_evals_at1000
LAUNCHER="$BASE/repo/scripts/run_qwen4b_93k_lora_hf_gh200.sh"
EVAL_SCRIPT="$BASE/repo/scripts/eval_qwen4b_base_losses_hf.py"
EVAL_OUTPUT="$RUN_ROOT/pre_lora_baseline_evals.json"
EVAL_LOG="$RUN_ROOT/pre_lora_baseline_evals.log"
LOG="$RUN_ROOT/add_evals_handoff.log"

echo "[$(date -Is)] waiting for complete checkpoint-1000" >>"$LOG"
while true; do
  if [[ -s "$TARGET/trainer_state.json" && -s "$TARGET/optimizer.pt" && -s "$TARGET/adapter_model.safetensors" ]]; then
    echo "[$(date -Is)] checkpoint-1000 is complete" >>"$LOG"
    break
  fi
  if ! tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    echo "[$(date -Is)] training session ended before checkpoint-1000; restarting from latest complete checkpoint" >>"$LOG"
    break
  fi
  sleep 15
done

if tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
  tmux send-keys -t "$TRAIN_SESSION" C-c
  for _ in $(seq 1 60); do
    tmux has-session -t "$TRAIN_SESSION" 2>/dev/null || break
    sleep 2
  done
  if tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    echo "[$(date -Is)] training did not exit after interrupt; closing old tmux session" >>"$LOG"
    tmux kill-session -t "$TRAIN_SESSION"
  fi
fi

if [[ ! -s "$EVAL_OUTPUT" ]]; then
  echo "[$(date -Is)] evaluating original NVARC and pre-LoRA 93K bases" >>"$LOG"
  if "$BASE/NeMo-RL/.venv/bin/python" -u "$EVAL_SCRIPT" \
    --model "original_nvarc=$BASE/models/qwen3_4b_grids15_sft139" \
    --model "pre_lora_step93000=$BASE/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf" \
    --output "$EVAL_OUTPUT" \
    --batch-size 16 \
    >"$EVAL_LOG" 2>&1; then
    echo "[$(date -Is)] baseline evaluations complete" >>"$LOG"
  else
    echo "[$(date -Is)] baseline evaluations failed; training will still resume (see $EVAL_LOG)" >>"$LOG"
  fi
fi

echo "[$(date -Is)] launching patched trainer with named eval datasets" >>"$LOG"
tmux new-session -d -s "$TRAIN_SESSION" "$LAUNCHER"
echo "[$(date -Is)] handoff complete" >>"$LOG"
