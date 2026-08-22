#!/usr/bin/env bash
set -Eeuo pipefail

# Five-update, no-evaluation MOSC preflight. It exercises every curriculum
# region once and compares revealed, shared AF/AG mixed, and action-count-
# matched zero-reveal contexts. It refuses to compete with an existing GPU job.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_mosc_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_mosc_cuda_smoke_20260811}"

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; then
  echo "[$(date -Is)] GPU is occupied; MOSC smoke did not start" >&2
  exit 75
fi
for path in "$PY" "$SOURCE_CONFIG" "$SOURCE" \
  "$TRAIN_DATA/eval_suite_manifest.json"; do
  test -e "$path" || { echo "missing MOSC smoke input: $path" >&2; exit 1; }
done

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another MOSC smoke owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

"$PY" -m pytest -q tests/test_mosc_curriculum.py \
  tests/test_drm_rl.py tests/test_train_drm_rl.py -k mosc
"$PY" -m py_compile models/mosc_curriculum.py models/drm_rl.py train_drm_rl.py
bash -n scripts/run_gh200_w2048_mosc_cuda_smoke.sh

run_arm() {
  local arm="$1" output="$RUN_ROOT/$1"
  shift
  local context_flags=("$@")
  test ! -e "$output/rl_run.json" || {
    echo "refusing to overwrite existing MOSC smoke arm: $output" >&2
    exit 1
  }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$output" \
      --run-name "w2048_mosc_${arm}_cuda_smoke" \
      --steps 5 --prompt-batch-size 2 --group-size 2 \
      --augmentation-views 2 --augmentation-view-mode full \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1 --local-advantage-coef 1 \
      --mosc "${context_flags[@]}" --mosc-patch-cells 4 \
      --mosc-cell-reward-weight 0.5 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 2 \
      --checkpoint-interval 5 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed 820191 --wandb-mode disabled --disable-compile
}

run_arm reveal --mosc-reveal-context
run_arm mixed --mosc-reveal-context --mosc-mixed-context
run_arm zero_reveal --no-mosc-reveal-context

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, math, sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {"status": "pass", "purpose": "mosc_cuda_smoke", "arms": {}}
for arm, expected_reveal, expected_mixed in (
    ("reveal", 1.0, 0.0),
    ("mixed", 1.0, 1.0),
    ("zero_reveal", 0.0, 0.0),
):
    rows = [json.loads(line) for line in (root / arm / "training_metrics.jsonl").read_text().splitlines() if line]
    assert len(rows) == 5
    assert [int(row["rl/mosc_region_stage"]) for row in rows] == [0, 1, 2, 3, 4]
    assert all(row["rl/mosc_enabled"] == 1.0 for row in rows)
    assert all(row["rl/mosc_reveal_context"] == expected_reveal for row in rows)
    assert all(row["rl/mosc_mixed_context"] == expected_mixed for row in rows)
    for row in rows:
        for key in ("rl/reward", "train/grad_norm", "train/steps_per_second",
                    "train/max_cuda_memory_allocated_gib"):
            assert math.isfinite(float(row[key]))
    summary["arms"][arm] = {
        "steps_per_second": rows[-1]["train/steps_per_second"],
        "peak_allocated_gib": max(row["train/max_cuda_memory_allocated_gib"] for row in rows),
        "mean_hidden_action_fraction": sum(row["rl/mosc_hidden_action_fraction"] for row in rows) / 5,
        "mean_active_group_fraction": sum(row["rl/active_group_fraction"] for row in rows) / 5,
        "final_grad_norm": rows[-1]["train/grad_norm"],
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/MOSC_CUDA_SMOKE_COMPLETE"
echo "[$(date -Is)] MOSC CUDA smoke complete"
