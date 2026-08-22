#!/usr/bin/env bash
set -euo pipefail

# Frozen support-only test of MDP-GRPO's multi-temperature group sampler.
# This is deliberately not an RL update: it first asks whether heterogeneous
# temperatures create more exact-mixed groups without destroying trajectory
# exactness or cell accuracy. Query labels are never loaded.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_psn_frontier_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
ODD_ROOT="${DRM_ODD_ROOT:-$BASE/runs/drm_w2048_odd_rollout_frontier_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$ODD_ROOT/ODD_ROLLOUT_FRONTIER_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_mdp_multitemperature_frontier_20260811}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for ODD rollout frontier: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] ODD complete; waiting for its CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$DATA/train/all__inputs.npy" "$DATA/identifiers.json"; do
  test -s "$path" || { echo "missing multi-temperature input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another multi-temperature launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export WANDB_MODE=disabled
export DISABLE_COMPILE=1
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_mdp_multitemperature_frontier.sh
  "$PY" -m py_compile scripts/analyze_drm_rollout_temperature_frontier.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_rollout_temperature_frontier.py
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
protocol=frozen support-only heterogeneous-temperature group frontier
paper=https://arxiv.org/abs/2606.06058
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
source_stage=width-2048 ordinary TTT-6250 checkpoint matched to HolderPO
data=$DATA
selection_scope=held-out official support reconstructions only
query_labels_loaded=false
model_updates=0
dynamic_online_complete_augmentations=true
common_prompts=true
prompt_group_quotas=arc15_hard100:47 arc2_full120:47
max_prompts_per_task=3
group_size=8
prompt_batch_size=16
baseline=homogeneous token0.9 position0.5
paper_schedule=token[0.1,0.4,0.7,1.0] position0.5
centered_schedule=token[0.3,0.6,0.9,1.2] position0.5
high_tail_schedule=token[0.6,0.9,1.2,1.5] position0.5
quality_guards=at most 2pp trajectory-exact and 0.5pp cell-accuracy regression
selection=mixed exact groups, oracle group exact, shaped reward std, trajectory exact
dual_anchor_note=rejected for binary exact because a constant all-wrong advantage has zero expected score-function gradient
promotion_note=only a positive frozen-policy sampler screen can justify matched behavior-corrected RL
EOF

if ! test -f "$RUN_ROOT/summary.json"; then
  "$PY" -u scripts/analyze_drm_rollout_temperature_frontier.py \
    --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
    --expected-checkpoint-sha256 "$SOURCE_SHA" \
    --data-path "$DATA" --output-dir "$RUN_ROOT" \
    --prompts 94 --prompt-group-quotas arc15_hard100=47,arc2_full120=47 \
    --max-prompts-per-task 3 --prompt-batch-size 16 \
    --group-size 8 --holdout-fraction 0.20 --seed 826811 \
    --baseline-arm baseline \
    --maximum-exact-regression 0.02 --maximum-cell-regression 0.005 \
    --arm baseline:0.9:0.5 \
    --schedule-arm paper_mdp:0.1,0.4,0.7,1.0:0.5 \
    --schedule-arm centered:0.3,0.6,0.9,1.2:0.5 \
    --schedule-arm high_tail:0.6,0.9,1.2,1.5:0.5
fi

"$PY" - "$RUN_ROOT/summary.json" "$SOURCE" "$SOURCE_SHA" "$DATA" <<'PY_VALIDATE'
import json, math, pathlib, sys
x = json.load(open(sys.argv[1]))
expected_checkpoint = str(pathlib.Path(sys.argv[2]).resolve())
expected_data = str(pathlib.Path(sys.argv[4]).resolve())
assert x["status"] == "complete" and x["model_updates"] == 0
assert x["query_labels_loaded"] is False
assert x["checkpoint"] == expected_checkpoint
assert x["checkpoint_sha256"] == sys.argv[3]
assert x["data_path"] == expected_data
assert x["selected_prompt_groups"] == {
    "arc15_hard100": 47,
    "arc2_full120": 47,
}
assert x["prompts"] == 94 and x["group_size"] == 8
assert len(x["arms"]) == 4
assert x["arms"][0]["name"] == "baseline"
arm_names = {row["name"] for row in x["arms"]}
assert x["selected"]["name"] in arm_names
assert isinstance(x["selected"]["quality_guard_passed"], bool)
for row in x["arms"]:
    assert row["checkpoint_sha256"] == sys.argv[3]
    assert row["prompt_fingerprint"] == x["prompt_fingerprint"]
    assert row["metrics"]["groups"] == 94
    assert row["metrics"]["trajectories"] == 752
    assert math.isfinite(row["runtime_seconds"])
    for value in row["metrics"].values():
        if isinstance(value, (int, float)):
            assert math.isfinite(value)
for row in x["arms"][1:]:
    assert row["sampling_mode"] == "heterogeneous_group_temperature"
    assert len(row["token_temperature_schedule"]) == 4
    assert row["replicas_per_temperature"] == 2
print(json.dumps(x["selected"], indent=2, sort_keys=True))
PY_VALIDATE

touch "$RUN_ROOT/MDP_MULTITEMPERATURE_FRONTIER_COMPLETE"
echo "[$(date -Is)] MDP multi-temperature frontier complete"
