#!/usr/bin/env bash
set -Eeuo pipefail

# Independent training-seed replication of the prespecified static HolderPO
# p=+2 treatment.  It keeps the source, data, optimizer, rollout budget, and
# evaluation seed fixed and evaluates AIRV-32 and AIRV-128 unconditionally.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_static_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
ORIGINAL_RUN="${DRM_ORIGINAL_HOLDER_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$CONJOINT_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
ORIGINAL_ARM="${DRM_ORIGINAL_HOLDER_ARM:-static_p2}"
HOLDER_P="${DRM_HOLDER_P:-2}"
REPLICATION_SEED="${DRM_REPLICATION_SEED:-820181}"
TERMINAL_MARKER="${DRM_TERMINAL_MARKER:-HOLDER_STATIC_REPLICATION_TERMINAL}"
RUN_LABEL="${DRM_RUN_LABEL:-holder_static_p2_replication}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=50
POLICY_EPOCHS=4
EXPECTED_UPDATES=$((RL_STEPS * POLICY_EPOCHS))
ORIGINAL_SEED=820081
EVAL_SEED=20260808

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for final conjoint control: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$BATCH_RUN/summary.json" \
  "$ORIGINAL_RUN/arms/$ORIGINAL_ARM/rl_run.json" \
  "$ORIGINAL_RUN/evals/$ORIGINAL_ARM/airv32/step_50/metrics.json" \
  "$ORIGINAL_RUN/evals/$ORIGINAL_ARM/airv128/step_50/metrics.json"; do
  test -s "$path" || { echo "missing Holder replication input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}
print(batch)
PY_BATCH
)"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another static Holder replication owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN_ROOT/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
export WANDB_DIR="$RUN_ROOT/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_w2048_holderpo_static_replication_launcher.py \
    tests/test_audit_ttt_eval_lineage.py \
    tests/test_audit_rl_training_activity.py \
    tests/test_train_drm_rl.py -k 'holder or static_replication or lineage'
  "$PY" -m py_compile train_drm_rl.py scripts/audit_rl_training_activity.py \
    scripts/audit_ttt_eval_lineage.py scripts/compare_arc_candidate_ranks.py
  bash -n scripts/run_gh200_w2048_holderpo_static_replication.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$CONJOINT_RUN/ttt/source/finetune_report.json" \
    --eval-data-root "$EVAL32" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL32/eval_suite_manifest.json" "$EVAL128/eval_suite_manifest.json" \
    "$ORIGINAL_RUN/arms/$ORIGINAL_ARM/rl_run.json" "$SOURCE" "$SOURCE_CONFIG" \
    "$RUN_ROOT/preflight.json" "$HOLDER_P" "$REPLICATION_SEED" \
    "$ORIGINAL_ARM" "$SOURCE_SHA" <<'PY_PREFLIGHT'
import json, sys
from pathlib import Path

train_path, eval32_path, eval128_path, original_path, source, source_config, output = map(Path, sys.argv[1:8])
holder_p, replication_seed, original_arm, source_sha = float(sys.argv[8]), int(sys.argv[9]), sys.argv[10], sys.argv[11]
expected = {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
for path, views in ((train_path, 0), (eval32_path, 32), (eval128_path, 128)):
    manifest = json.loads(path.read_text())
    assert manifest["num_aug"] == views
    assert manifest["seed"] == 20260808
    assert manifest["task_groups"] == expected
original = json.loads(original_path.read_text())
assert Path(original["load_checkpoint"]) == source
assert Path(original["source_config"]) == source_config
assert Path(original["data_path"]) == train_path.parent
assert original["seed"] == 820081
assert original["holder_p_start"] == holder_p and original["holder_p_end"] == holder_p
assert original["steps"] == 50 and original["policy_epochs"] == 4
assert original["optimizer"] == "adamw" and original["learning_rate"] == 1e-6
assert original["group_size"] == 4 and original["augmentation_views"] == 2
assert original["prompt_batch_size"] == 8
assert original["exact_reward_mode"] == "decoded"
payload = {
    "status": "pass",
    "purpose": "independent_training_seed_replication",
    "original_training_seed": 820081,
    "replication_training_seed": replication_seed,
    "evaluation_seed": 20260808,
    "selection_is_label_informed": False,
    "source_selection_was_label_informed": True,
    "tasks": 220,
    "queries": 272,
    "holder_p": holder_p,
    "original_arm": original_arm,
    "source_sha256": source_sha,
    "rollout_batches": 50,
    "policy_epochs": 4,
    "optimizer_updates": 200,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PREFLIGHT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing incomplete static Holder replication smoke" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name "${RUN_LABEL}_smoke" \
      --steps 1 --policy-epochs 2 --holder-p-start "$HOLDER_P" --holder-p-end "$HOLDER_P" \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 2 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$REPLICATION_SEED" --wandb-mode disabled --disable-compile
  "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" \
    "$REPLICATION_SEED" "$HOLDER_P" <<'PY_SMOKE'
import json, math, sys
metadata = json.load(open(sys.argv[1]))
rows = [json.loads(line) for line in open(sys.argv[2]) if line.strip()]
assert metadata["seed"] == int(sys.argv[3])
assert metadata["holder_p_start"] == metadata["holder_p_end"] == float(sys.argv[4])
assert metadata["augmentation_views"] == 2 and metadata["policy_epochs"] == 2
assert len(rows) == 1 and math.isfinite(float(rows[0]["train/grad_norm"]))
assert float(rows[0]["train/steps_per_second"]) > 0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi
if ! test -f "$RUN_ROOT/CUDA_SMOKE_CHECKPOINT_CLEANED"; then
  rm -f "$RUN_ROOT/cuda_smoke/step_1"
  touch "$RUN_ROOT/CUDA_SMOKE_CHECKPOINT_CLEANED"
fi

ARM="$RUN_ROOT/arm"
CHECKPOINT="$ARM/step_$RL_STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$ARM/rl_run.json" || {
    echo "refusing incomplete static Holder replication arm" >&2; exit 1;
  }
  mkdir -p "$ARM"
  env DISABLE_COMPILE=1 WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$ARM" \
      --run-name "w2048_${RUN_LABEL}_seed${REPLICATION_SEED}" \
      --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" \
      --holder-p-start "$HOLDER_P" --holder-p-end "$HOLDER_P" \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$REPLICATION_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
fi

"$PY" - "$ARM/rl_run.json" "$REPLICATION_SEED" "$HOLDER_P" <<'PY_METADATA'
import json, sys
metadata = json.load(open(sys.argv[1]))
assert metadata["seed"] == int(sys.argv[2])
assert metadata["steps"] == 50 and metadata["policy_epochs"] == 4
assert metadata["holder_p_start"] == metadata["holder_p_end"] == float(sys.argv[3])
assert metadata["optimizer"] == "adamw" and metadata["learning_rate"] == 1e-6
assert metadata["group_size"] == 4 and metadata["augmentation_views"] == 2
assert metadata["exact_reward_mode"] == "decoded"
PY_METADATA
"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$CHECKPOINT" \
  --metadata "$ARM/rl_run.json" --metrics "$ARM/training_metrics.jsonl" \
  --objective holder --expected-checkpoint-step "$RL_STEPS" \
  --expected-total-steps "$RL_STEPS" \
  --expected-optimizer-updates "$EXPECTED_UPDATES" \
  --output "$ARM/activity_audit.json" >/dev/null

evaluate() {
  local views="$1" data="$EVAL32"
  test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/eval_airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$CHECKPOINT" --output-dir "$out" --step "$RL_STEPS" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
        +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$views" "$CHECKPOINT" <<'PY_EVAL_AUDIT'
import json, math, sys
from collections import Counter
from pathlib import Path

path, views, checkpoint = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
payload = json.loads(path.read_text())
assert payload["step"] == 50
assert Path(payload["checkpoint"]).resolve() == checkpoint.resolve()
metrics = payload["metrics"]
for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
    for k in (1, 2, 5, 10, views):
        assert math.isfinite(float(metrics[f"{group}/pass@{k}"]))
queries = json.loads((path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text())["queries"]
assert len(queries) == 272
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard100": 100,
    "arc2_full120": 172,
}
PY_EVAL_AUDIT
}

evaluate 32
evaluate 128

mkdir -p "$RUN_ROOT/analysis"
paired_pids=()
for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$ORIGINAL_RUN/evals/$ORIGINAL_ARM/airv$views/step_50/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/eval_airv$views/step_50/evaluators/ARC/candidate_diagnostics.json" \
    --paired-samples 100000 --seed $((REPLICATION_SEED + views)) \
    --output "$RUN_ROOT/analysis/original_vs_replication_airv$views.json" >/dev/null &
  paired_pids+=("$!")
done
for pid in "${paired_pids[@]}"; do wait "$pid"; done

"$PY" - "$RUN_ROOT" "$ORIGINAL_RUN" "$ORIGINAL_ARM" "$HOLDER_P" \
  "$REPLICATION_SEED" <<'PY_SUMMARY'
import json, statistics, sys
from pathlib import Path

root, original = map(Path, sys.argv[1:3])
original_arm, holder_p, replication_seed = sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
rows = []
for name, base in (("original_seed820081", original / f"evals/{original_arm}"),
                   (f"replication_seed{replication_seed}", root)):
    for views in (32, 128):
        if name.startswith("original"):
            path = base / f"airv{views}/step_50/metrics.json"
        else:
            path = base / f"eval_airv{views}/step_50/metrics.json"
        payload = json.loads(path.read_text())
        metrics = payload["metrics"]
        diagnostics = json.loads(
            (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
        )
        row = {"name": name, "airv": views, "metrics_path": str(path)}
        for group, prefix in (("ARC", "combined"),
                              ("ARC/arc15_hard100", "arc15"),
                              ("ARC/arc2_full120", "arc2")):
            for k in (1, 2, 5, 10, views):
                row[f"{prefix}_pass@{k}"] = float(metrics[f"{group}/pass@{k}"])
        row["cell_accuracy"] = float(metrics["all"]["accuracy"])
        row["shape_accuracy"] = float(metrics["all"]["shape_accuracy"])
        row["oracle_queries"] = sum(
            query.get("correct_rank") is not None for query in diagnostics["queries"]
        )
        rows.append(row)

deltas = []
for views in (32, 128):
    first, second = [row for row in rows if row["airv"] == views]
    deltas.append({
        "airv": views,
        **{
            key: second[key] - first[key]
            for key in first
            if key not in {"name", "airv", "metrics_path"}
        },
    })
training = [json.loads(line) for line in (root / "arm/training_metrics.jsonl").read_text().splitlines() if line]
summary = {
    "schema_version": 1,
    "status": "complete",
    "protocol": f"independent HolderPO p={holder_p:g} training-seed replication",
    "selection_is_label_informed": False,
    "source_selection_was_label_informed": True,
    "original_training_seed": 820081,
    "replication_training_seed": replication_seed,
    "holder_p": holder_p,
    "original_arm": original_arm,
    "evaluation_seed": 20260808,
    "rows": rows,
    "replication_minus_original": deltas,
    "paired_task_reports": {
        str(views): str(root / f"analysis/original_vs_replication_airv{views}.json")
        for views in (32, 128)
    },
    "replication_training": {
        "mean_reward": statistics.fmean(float(row["rl/reward"]) for row in training),
        "mean_grad_norm": statistics.fmean(float(row["train/grad_norm"]) for row in training),
        "updates": int(training[-1]["train/optimizer_updates"]),
    },
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

rm -f "$RUN_ROOT/BLOCKED"
touch "$RUN_ROOT/$TERMINAL_MARKER"
echo "[$(date -Is)] HolderPO independent-seed replication complete: p=$HOLDER_P"
