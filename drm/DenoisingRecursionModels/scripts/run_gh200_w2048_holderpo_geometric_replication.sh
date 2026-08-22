#!/usr/bin/env bash
set -Eeuo pipefail

# Matched seed-820181 geometric Holder control.  Together with the completed
# static-p=2 replication, this identifies whether the Holder treatment effect
# reproduces rather than merely comparing two absolute scores across seeds.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_geometric_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
TWO_STAGE_RUN="${DRM_TWO_STAGE_RUN:-$BASE/runs/drm_w2048_holderpo_two_stage_20260811}"
STATIC_REPLICATION_RUN="${DRM_STATIC_REPLICATION_RUN:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
ORIGINAL_RUN="${DRM_ORIGINAL_HOLDER_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_holderpo_geometric_p0_replication_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$TWO_STAGE_RUN/HOLDER_TWO_STAGE_TERMINAL}"

mkdir -p "$RUN_ROOT"
exec 8>"$RUN_ROOT/factorial_launcher.lock"
flock -n 8 || { echo "another matched geometric Holder launcher owns the lock"; exit 0; }
factorial_blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN_ROOT/FACTORIAL_BLOCKED"
  exit "$status"
}
trap factorial_blocked ERR INT TERM

export DRM_ROOT="$ROOT"
export DRM_RUN_ROOT="$RUN_ROOT"
export DRM_WAIT_MARKER="$WAIT_MARKER"
export DRM_ORIGINAL_HOLDER_RUN="$ORIGINAL_RUN"
export DRM_ORIGINAL_HOLDER_ARM=geometric_p0
export DRM_HOLDER_P=0
export DRM_REPLICATION_SEED=820181
export DRM_TERMINAL_MARKER=HOLDER_GEOMETRIC_REPLICATION_BASE_COMPLETE
export DRM_RUN_LABEL=holder_geometric_p0_replication

bash "$ROOT/scripts/run_gh200_w2048_holderpo_static_replication.sh"

for path in \
  "$RUN_ROOT/summary.json" \
  "$RUN_ROOT/HOLDER_GEOMETRIC_REPLICATION_BASE_COMPLETE" \
  "$STATIC_REPLICATION_RUN/summary.json" \
  "$STATIC_REPLICATION_RUN/analysis/terminal_audit.json"; do
  test -e "$path" || { echo "missing matched Holder input: $path" >&2; exit 1; }
done

mkdir -p "$RUN_ROOT/analysis"
paired_pids=()
for views in 32 128; do
  "$PY" "$ROOT/scripts/compare_arc_candidate_ranks.py" \
    --control "$RUN_ROOT/eval_airv$views/step_50/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$STATIC_REPLICATION_RUN/eval_airv$views/step_50/evaluators/ARC/candidate_diagnostics.json" \
    --paired-samples 100000 --seed $((820281 + views)) \
    --output "$RUN_ROOT/analysis/geometric_vs_static_seed820181_airv$views.json" >/dev/null &
  paired_pids+=("$!")
done
for pid in "${paired_pids[@]}"; do wait "$pid"; done

PREFIX_OUT="$RUN_ROOT/analysis/airv_prefix_consistency"
mkdir -p "$PREFIX_OUT"
"$PY" "$ROOT/scripts/replay_arc_airv_prefixes.py" \
  --view-diagnostics "$RUN_ROOT/eval_airv128/step_50/evaluators/ARC/view_diagnostics.json" \
  --candidate-diagnostics "$RUN_ROOT/eval_airv128/step_50/evaluators/ARC/candidate_diagnostics.json" \
  --prefix-budgets 32 128 --pass-k 1 2 5 10 32 \
  --output "$PREFIX_OUT/prefix_replay.json"
"$PY" "$ROOT/scripts/audit_airv_prefix_consistency.py" \
  --replay "$PREFIX_OUT/prefix_replay.json" \
  --standalone-metrics "$RUN_ROOT/eval_airv32/step_50/metrics.json" \
  --budget 32 \
  --standalone-data "$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808" \
  --maximum-data "$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808" \
  --output "$PREFIX_OUT/audit.json"

"$PY" "$ROOT/scripts/analyze_holder_seed_factorial.py" \
  --original-run "$ORIGINAL_RUN" \
  --static-replication-run "$STATIC_REPLICATION_RUN" \
  --geometric-replication-run "$RUN_ROOT" \
  --output "$RUN_ROOT/analysis/matched_holder_factorial.json"

# Preserve both evaluated model endpoints. Remove only post-training optimizer
# recovery and disposable smoke model files after the complete factorial audit.
test -s "$RUN_ROOT/arm/step_50"
test -s "$RUN_ROOT/analysis/matched_holder_factorial.json"
find "$RUN_ROOT/arm" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN_ROOT/cuda_smoke/step_1" \
  "$RUN_ROOT/cuda_smoke/training_state_step_1.pt"
touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
rm -f "$RUN_ROOT/FACTORIAL_BLOCKED"
touch "$RUN_ROOT/HOLDER_GEOMETRIC_REPLICATION_TERMINAL"
echo "[$(date -Is)] matched geometric Holder replication complete"
