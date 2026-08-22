#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
BATCH="${DRM_PROMPT_BATCH:?set DRM_PROMPT_BATCH}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
SOURCE_ROOT="$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811/final/muon_0015/checkpoints"
SOURCE="$SOURCE_ROOT/step_830"
SOURCE_SHA=3e6dc226569ed3796d1f1a26a5303b8072d1a6b0645d419c7737a655ad950ca4
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"

test -s "$PY" && test -s "$SOURCE" && test -s "$SOURCE_ROOT/all_config.yaml"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
mkdir -p "$RUN/arm" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
  --source-config "$SOURCE_ROOT/all_config.yaml" --load-checkpoint "$SOURCE" \
  --data-path "$DATA" --output-dir "$RUN/arm" --run-name "w1280_gempo_capacity_b${BATCH}" \
  --steps 1 --policy-epochs 1 --prompt-batch-size "$BATCH" --group-size 4 \
  --augmentation-views 2 --augmentation-view-mode full \
  --view-credit-mode transform_pooled --view-pool-normalization group_std \
  --generalization-advantage-coef 0 --local-advantage-coef 1 \
  --gradient-boundaries 1 --gradient-boundary-selection random_uniform_all \
  --wd1-mask-samples 1 --optimizer adamw --learning-rate 1.5e-6 \
  --sft-coef 0 --position-coef 0 --entropy-coef 0 --on-policy-elbo-coef 0 \
  --token-temperature 0.9 --position-temperature 0.5 \
  --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
  --seed 820260 --disable-compile --token-objective gempo \
  --gempo-temperature 2 --gempo-negative-floor 0 --wandb-mode disabled

"$PY" - "$RUN" "$BATCH" "$SOURCE" "$SOURCE_SHA" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); batch=int(sys.argv[2]); source=Path(sys.argv[3]); expected=sys.argv[4]
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
rows=[json.loads(line) for line in (root/'arm/training_metrics.jsonl').read_text().splitlines() if line.strip()]
assert len(rows)==1 and rows[0]['step']==1
r=rows[0]
payload={'status':'complete','prompt_batch':batch,
 'effective_prompt_batch':int(r['train/effective_prompt_batch']),
 'peak_allocated_gib':float(r['train/max_cuda_memory_allocated_gib']),
 'peak_reserved_gib':float(r['train/max_cuda_memory_reserved_gib']),
 'steps_per_second':float(r['train/steps_per_second']),
 'source_checkpoint':str(source),'source_sha256':expected}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY
rm -f "$RUN/arm/step_1" "$RUN/arm"/training_state_step_*.pt
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"; touch "$RUN/COMPLETE"
