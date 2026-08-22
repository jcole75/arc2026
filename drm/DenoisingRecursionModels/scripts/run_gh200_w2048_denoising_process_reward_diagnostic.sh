#!/usr/bin/env bash
set -euo pipefail

# Zero-update support diagnostic for ACL-2026 denoising process rewards.  It is
# serialized after the early-step-focus ablation and before the older
# denoising-progress RL arm, so only one GH200-producing frontier exists.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_srpo_reset_diagnostic_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
EARLY_RUN="${DRM_EARLY_RUN:-$BASE/runs/drm_w2048_conjoint50k_early_step_focus_rl_20260810}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
DATA="${DRM_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_denoising_process_reward_diagnostic_20260810}"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$EARLY_RUN/EARLY_STEP_FOCUS_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for early-step-focus RL ablation"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" || {
  echo "missing factorial completion marker" >&2
  exit 1
}
for path in \
  "$FACTORIAL_RUN/selected_sources.json" \
  "$DATA/eval_suite_manifest.json" \
  "$DATA/train/all__inputs.npy" \
  "$DATA/train/all__labels.npy" \
  "$DATA/identifiers.json" \
  scripts/diagnose_denoising_process_rewards.py \
  tests/test_diagnose_denoising_process_rewards.py; do
  test -s "$path" || { echo "missing DPR diagnostic input: $path" >&2; exit 1; }
done

"$PY" - "$FACTORIAL_RUN/selected_sources.json" "$DATA/eval_suite_manifest.json" \
  "$RUN_ROOT/source.json" <<'PY_SOURCE'
import hashlib,json,sys
from pathlib import Path

selected_path,manifest_path,out_path=map(Path,sys.argv[1:])
selected=json.loads(selected_path.read_text())
rows={row['arm']:row for row in selected['sources']}
assert set(rows)=={'matched_control','input_denoising_lite_annealed_aux'}
assert selected['source_selection_uses_query_labels'] is False
row=rows['input_denoising_lite_annealed_aux']
checkpoint=Path(row['checkpoint']); config=Path(row['source_config'])
assert checkpoint.is_file() and config.is_file()
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8<<20),b''):
            digest.update(block)
    return digest.hexdigest()
assert sha(checkpoint)==row['checkpoint_sha256']
assert sha(config)==row['source_config_sha256']
manifest=json.loads(manifest_path.read_text())
assert manifest['num_aug']==0
assert manifest['task_groups']=={
    'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
    'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
out_path.write_text(json.dumps(row,indent=2,sort_keys=True)+'\n')
print(json.dumps(row,indent=2,sort_keys=True))
PY_SOURCE

eval "$("$PY" - "$RUN_ROOT/source.json" <<'PY_ENV'
import json,shlex,sys
row=json.load(open(sys.argv[1]))
print('SOURCE='+shlex.quote(row['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(row['source_config']))
print('SOURCE_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_ENV
)"

"$PY" -m pytest -q \
  tests/test_diagnose_denoising_process_rewards.py \
  tests/test_diagnose_self_reset_suffixes.py \
  tests/test_train_drm_rl.py -k 'dpr or self_reset_suffix'
"$PY" -m py_compile scripts/diagnose_denoising_process_rewards.py

if ! test -f "$RUN_ROOT/DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE"; then
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u scripts/diagnose_denoising_process_rewards.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$DATA" --output-dir "$RUN_ROOT" \
      --max-prompts 94 \
      --prompt-group-quotas arc15_hard100=47,arc2_full120=47 \
      --max-prompts-per-task 1 \
      --prompt-batch-size 2 --augmentation-views 2 \
      --group-size 4 --suffix-branches 3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --seed 820197 --disable-compile
fi

"$PY" - "$RUN_ROOT/summary.json" "$RUN_ROOT/dpr_tensors.pt" \
  "$SOURCE" "$SOURCE_SHA" "$DATA" <<'PY_VALIDATE'
import hashlib,json,math,sys
from pathlib import Path

summary_path,tensor_path,source,source_sha,data=sys.argv[1:]
summary=json.load(open(summary_path)); tensor=Path(tensor_path)
assert summary['status']=='complete'
assert summary['protocol']=='support-only zero-update denoising process reward diagnostic'
assert summary['source_checkpoint']==str(Path(source).resolve())
assert summary['source_checkpoint_sha256']==source_sha
assert summary['data_path']==str(Path(data).resolve())
assert summary['data_split']=='train support only'
assert summary['query_labels_loaded'] is False
assert summary['optimizer_updates']==0
assert summary['dynamic_online_augmentations']=='complete task-consistent D4/color/translation'
metrics=summary['metrics']
assert metrics['original_prompt_count']==94
assert metrics['prompt_group_quotas']=={'arc15_hard100':47,'arc2_full120':47}
assert metrics['prompt_group_counts']==metrics['prompt_group_quotas']
assert metrics['max_prompts_per_task']==1
assert metrics['sampled_unique_task_count']==94
assert summary['sample_provenance']['prompt_group_counts']==metrics['prompt_group_quotas']
assert len(summary['sample_provenance']['sampled_task_identifiers'])==94
assert len(set(summary['sample_provenance']['sampled_task_identifiers']))==94
assert metrics['prompt_view_count']==188
assert metrics['augmentation_views']==2
assert metrics['group_size']==4
assert metrics['suffix_branches']==3
for key in (
    'base_candidate_exact_fraction','base_mixed_group_fraction',
    'suffix_candidate_exact_fraction','process_reward_mean',
    'process_reward_std','estimated_action_compute_multiplier',
):
    assert math.isfinite(float(metrics[key])),(key,metrics[key])
by_boundary=metrics['by_selected_boundary_step']
assert by_boundary and sum(row['rollout_count'] for row in by_boundary.values())==752
for step,row in by_boundary.items():
    assert 0<int(step)<15,(step,row)
    for key in ('process_success_mean','process_reward_mean','process_reward_std'):
        assert math.isfinite(float(row[key])),(step,key,row[key])
assert tensor.is_file() and tensor.stat().st_size>0
digest=hashlib.sha256(tensor.read_bytes()).hexdigest()
assert digest==summary['dpr_tensors_sha256']
assert isinstance(summary['promotion_gate']['promote_matched_training_arm'],bool)
PY_VALIDATE

touch "$RUN_ROOT/DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] denoising-process-reward diagnostic complete: $RUN_ROOT/summary.json"
