#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRETRAIN_RUN="${DRM_PRETRAIN_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808}"
PRETRAIN_CKPT="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
SOURCE="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
GEOMETRY_RUN="${DRM_GEOMETRY_RUN:-$BASE/runs/drm_w2048_conjoint50k_update_geometry_20260809}"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
TREATMENT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
TTT_BATCH=16
# The selected batch is 16; 6,250 optimizer steps therefore expose exactly
# 100,000 dynamically augmented support examples per arm.
TTT_STEPS=6250
EVAL_BATCH=192
EVAL_SEED=20260808

mkdir -p "$RUN_ROOT" "$RUN_ROOT/ttt" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

# Raw per-view provenance was added after some isolated evaluation checkouts
# were frozen.  Feature-detect it instead of passing an unknown ARC evaluator
# keyword: create_evaluators historically warns and continues with no ARC
# evaluator on constructor failure, which would waste the entire AIRV run and
# produce no pass metrics.  Prefix replay is optional; authoritative AIRV-N
# evaluation is not.
SAVE_VIEW_DIAGNOSTICS_SUPPORTED="$($PY - <<'PY_VIEW_CAPABILITY'
import inspect
from evaluators.arc import ARC
print('true' if 'save_view_diagnostics' in inspect.signature(ARC).parameters else 'false')
PY_VIEW_CAPABILITY
)"
export SAVE_VIEW_DIAGNOSTICS_SUPPORTED
echo "[$(date -Is)] raw view diagnostics supported=$SAVE_VIEW_DIAGNOSTICS_SUPPORTED"

# Fail before acquiring the GPU if this waiting worktree predates the
# stage-local input-denoising schedule. The matched 50k pretraining source is
# archived separately; this audit covers the code that will perform TTT.
"$PY" - "$RUN_ROOT/evaluator_code_audit.json" <<'PY_EVALUATOR_CODE_AUDIT'
import hashlib
import inspect
import json
import sys
import types
from pathlib import Path

import evaluate_checkpoint
import pretrain
from evaluators.arc import ARC
from models.recursive_reasoning import rm
from scripts.analyze_arc_submission import analyze as analyze_submission
from scripts.compare_arc_candidate_ranks import compare_candidate_diagnostics

out = Path(sys.argv[1])
scale = pretrain._input_denoising_anneal_scale
checks = {
    "before_anneal": scale(
        step=50, total_steps=100, start_fraction=0.5, end_fraction=0.9
    ),
    "mid_anneal": scale(
        step=70, total_steps=100, start_fraction=0.5, end_fraction=0.9
    ),
    "clean_tail_start": scale(
        step=90, total_steps=100, start_fraction=0.5, end_fraction=0.9
    ),
    "clean_endpoint": scale(
        step=100, total_steps=100, start_fraction=0.5, end_fraction=0.9
    ),
}
assert checks == {
    "before_anneal": 1.0,
    "mid_anneal": 0.5,
    "clean_tail_start": 0.0,
    "clean_endpoint": 0.0,
}, checks
attach_source = inspect.getsource(pretrain._attach_input_denoising_controls)
model_source = inspect.getsource(rm)
assert "input_denoising_effective_clean_probability" in attach_source
assert "input_denoising_aux_scale" in attach_source
assert "input_denoising_aux_scale" in model_source
assert "save_view_diagnostics" in inspect.signature(ARC).parameters

# Historical checkpoints were trained before several optional inference
# switches existed in ArchConfig. Exercise the exact report helper here so a
# missing getattr default fails before a multi-hour GPU evaluation rather than
# after all candidate generation has completed.
historical_inference_metadata = (
    evaluate_checkpoint._optional_drm_inference_metadata(types.SimpleNamespace())
)
assert historical_inference_metadata["drm_iddm"] == {
    "enabled": False,
    "lambda": 1.0,
    "transition": "hard_goal_stay_absorbing_mask_prior_flip",
}
assert not historical_inference_metadata["drm_running_confidence_remasking"][
    "enabled"
]
assert (
    historical_inference_metadata["drm_running_confidence_remasking"]["state"]
    == "last_fill_token_and_confidence"
)
json.dumps(historical_inference_metadata, allow_nan=False)

# The paired rank audit is deliberately deferred until every expensive GPU
# arm is complete.  Verify its CLI implementation contract up front so an
# isolated checkout cannot fail hours later because the launcher is newer than
# the comparison helper.
rank_signature = inspect.signature(compare_candidate_diagnostics)
assert "paired_samples" in rank_signature.parameters
assert "seed" in rank_signature.parameters

shape_smoke = analyze_submission(
    {
        "group::task": [
            {"attempt_1": [[1, 2]], "attempt_2": [[0, 0]]}
        ]
    },
    {
        "group::task": {
            "train": [],
            "test": [{"input": [[9]], "output": [[1, 2]]}],
        }
    },
)
assert shape_smoke["query_count"] == 1
assert shape_smoke["top2_exact"] == 1.0
assert shape_smoke["groups"]["group"]["top2_exact"] == 1.0

def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

files = [
    Path("pretrain.py"),
    Path("finetune_checkpoint.py"),
    Path("evaluate_checkpoint.py"),
    Path("evaluators/arc.py"),
    Path("models/drm_rl.py"),
    Path("models/recursive_reasoning/rm.py"),
    Path("models/losses.py"),
    Path("models/input_denoising_adapter.py"),
    Path("configs/arch/drm_support_w2048_c4_edit_elastic_anchored_input_denoising_lite.yaml"),
    Path("configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval.yaml"),
    Path("configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval.yaml"),
    Path("scripts/run_gh200_w2048_conjoint50k_full_eval.sh"),
    Path("scripts/summarize_conjoint_full_eval.py"),
    Path("scripts/compare_arc_candidate_ranks.py"),
    Path("scripts/compare_arc_shape_diagnostics.py"),
    Path("scripts/analyze_arc_submission.py"),
    Path("scripts/audit_finetune_input_denoising_endpoint.py"),
    Path("scripts/audit_ttt_data_separation.py"),
    Path("scripts/replay_arc_airv_prefixes.py"),
]
payload = {
    "format_version": 1,
    "status": "pass",
    "purpose": "code used for post-pretraining TTT and evaluation",
    "anneal_scale_checks": checks,
    "final_ttt_fraction_clean": 0.10,
    "inference_input_denoising": False,
    "historical_inference_report_compatibility": historical_inference_metadata,
    "paired_rank_inference_contract": ["paired_samples", "seed"],
    "raw_view_diagnostics_supported": True,
    "file_sha256": {str(path): sha(path) for path in files},
}
out.parent.mkdir(parents=True, exist_ok=True)
temporary = out.with_suffix(out.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(out)
print(json.dumps(payload, indent=2, sort_keys=True))
PY_EVALUATOR_CODE_AUDIT
touch "$RUN_ROOT/EVALUATOR_CODE_AUDIT_COMPLETE"

for path in "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" "$TRAIN_DATA/train/all__labels.npy" \
  "$TRAIN_DATA/test/all__inputs.npy" "$TRAIN_DATA/test/all__labels.npy" \
  "$TRAIN_DATA/test_puzzles.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required suite artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/SUITE_AUDIT_COMPLETE"; then
  "$PY" - "$TRAIN_DATA" "$EVAL32" "$EVAL128" \
    "$RUN_ROOT/suite_audit.json" <<'PY_SUITE_AUDIT'
import hashlib,json,sys
from pathlib import Path
import numpy as np

train_root,eval32_root,eval128_root,out=map(Path,sys.argv[1:])
manifests={}
for name,root,expected_aug in (
    ('train',train_root,0),('airv32',eval32_root,32),
    ('airv128',eval128_root,128),
):
    path=root/'eval_suite_manifest.json'
    manifest=json.loads(path.read_text())
    assert manifest['num_aug']==expected_aug,(name,manifest['num_aug'])
    assert manifest['task_groups']=={
        'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
        'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
    },(name,manifest['task_groups'])
    manifests[name]=manifest

train_inputs=np.load(train_root/'train/all__inputs.npy',mmap_mode='r')
train_labels=np.load(train_root/'train/all__labels.npy',mmap_mode='r')
test_inputs=np.load(train_root/'test/all__inputs.npy',mmap_mode='r')
test_labels=np.load(train_root/'test/all__labels.npy',mmap_mode='r')
assert train_inputs.shape==train_labels.shape==(758,900),train_inputs.shape
assert test_inputs.shape==test_labels.shape==(272,900),test_inputs.shape
train_ids=np.load(train_root/'train/all__puzzle_identifiers.npy')
test_ids=np.load(train_root/'test/all__puzzle_identifiers.npy')
assert train_ids.shape==test_ids.shape==(220,),(train_ids.shape,test_ids.shape)
assert set(train_ids.tolist())==set(test_ids.tolist())
test_puzzles=json.loads((train_root/'test_puzzles.json').read_text())
assert len(test_puzzles)==220,len(test_puzzles)
assert sum(k.startswith('arc15_hard100::') for k in test_puzzles)==100
assert sum(k.startswith('arc2_full120::') for k in test_puzzles)==120

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

payload={
    'status':'pass',
    'ttt_split':'train only; 758 official support pairs',
    'evaluation_split':'test only; 272 official query outputs',
    'tasks':{'arc15_hard100':100,'arc2_full120':120},
    'rows':{'train_support':758,'test_query':272},
    'sequence_length':900,
    'shared_task_identifier_count':220,
    'query_labels_used_for_ttt':False,
    'manifests':{
        name:{'path':str(root/'eval_suite_manifest.json'),
              'sha256':sha(root/'eval_suite_manifest.json'),
              'num_aug':manifests[name]['num_aug']}
        for name,root in (
            ('train',train_root),('airv32',eval32_root),
            ('airv128',eval128_root)
        )
    },
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUITE_AUDIT
  touch "$RUN_ROOT/SUITE_AUDIT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/TTT_DATA_SEPARATION_AUDIT_COMPLETE"; then
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source finetune_checkpoint.py --data-root "$TRAIN_DATA" \
    --output "$RUN_ROOT/ttt_data_separation_audit.json"
  touch "$RUN_ROOT/TTT_DATA_SEPARATION_AUDIT_COMPLETE"
fi

while ! test -f "$PRETRAIN_RUN/CONJOINT_50K_PRETRAIN_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched conjoint 50k checkpoints"
  sleep 30
done
while ! test -f "$PRETRAIN_RUN/CHECKPOINT_AUDITS_COMPLETE"; do
  echo "[$(date -Is)] waiting for tensor-level conjoint checkpoint audits"
  sleep 30
done
for path in "$SOURCE" "$PRETRAIN_CKPT/matched_control/step_1650000" \
  "$PRETRAIN_CKPT/input_denoising_lite/step_1650000" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/CHECKPOINT_AUDIT_COMPLETE"; then
  "$PY" - "$SOURCE" "$PRETRAIN_RUN/input_denoising_lite/run_manifest.json" \
    "$PRETRAIN_RUN/matched_control/run_manifest.json" \
    "$PRETRAIN_CKPT/input_denoising_lite/step_1650000" \
    "$PRETRAIN_CKPT/matched_control/step_1650000" \
    "$PRETRAIN_CKPT/input_denoising_lite/all_config.yaml" \
    "$PRETRAIN_CKPT/matched_control/all_config.yaml" \
    "$RUN_ROOT/checkpoint_audit.json" <<'PY_CHECKPOINT_AUDIT'
import hashlib,json,sys
from pathlib import Path
import yaml

(
    source,treatment_manifest_path,control_manifest_path,treatment_checkpoint,
    control_checkpoint,treatment_config_path,control_config_path,out,
)=map(Path,sys.argv[1:])

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

treatment=json.loads(treatment_manifest_path.read_text())
control=json.loads(control_manifest_path.read_text())
assert treatment['arm']=='input_denoising_lite'
assert control['arm']=='matched_control'
shared=(
    'protocol','source_checkpoint','source_checkpoint_sha256',
    'source_config','source_config_sha256','start_step','stop_step',
    'resume_checkpoint','resume_step',
    'global_batch_size','optimizer','lr','data_sampling_weights',
    'data_sampling_weight_unit','realized_examples_per_batch',
    'realized_example_fractions','seed','dynamic_online_augmentation',
)
for key in shared:
    assert treatment[key]==control[key],(key,treatment[key],control[key])
assert treatment['data_sampling_weight_unit']=='example'
assert treatment['realized_examples_per_batch']==[51,10,3]
assert treatment['source_checkpoint_sha256']==sha(source)
for manifest in (treatment,control):
    assert manifest['resume_step']==manifest['start_step'],manifest
    assert manifest['resume_checkpoint']==manifest['source_checkpoint'],manifest

for suffix in (
    'models/recursive_reasoning/rm.py','models/losses.py',
    'models/input_denoising_adapter.py',
    'drm_pool_nvarc_v2_all_seed42/mixture_manifest.json',
    'drm_pool_arc_mega_8m_seed1039/mixture_manifest.json',
    'drm_pool_arc_gen_v2_all_seed2036/mixture_manifest.json',
):
    t={k:v for k,v in treatment['artifact_sha256'].items() if k.endswith(suffix)}
    c={k:v for k,v in control['artifact_sha256'].items() if k.endswith(suffix)}
    assert len(t)==len(c)==1,(suffix,t,c)
    assert next(iter(t.values()))==next(iter(c.values())),suffix

treatment_sha=sha(treatment_checkpoint); control_sha=sha(control_checkpoint)
assert treatment['final_checkpoint']==str(treatment_checkpoint)
assert control['final_checkpoint']==str(control_checkpoint)
assert treatment['final_checkpoint_sha256']==treatment_sha
assert control['final_checkpoint_sha256']==control_sha
assert treatment_sha!=control_sha

treatment_config=yaml.safe_load(treatment_config_path.read_text())
control_config=yaml.safe_load(control_config_path.read_text())
treatment_arch=treatment_config['arch']; control_arch=control_config['arch']
assert treatment_arch.get('input_denoising',False) is True
assert control_arch.get('input_denoising',False) is False
assert treatment_arch.get('input_denoising_aux_weight') == 0.03
assert treatment_arch.get('input_denoising_feedback',False) is False
assert treatment_arch.get('input_denoising_clean_probability') == 0.5
assert treatment_arch.get('input_denoising_mask_rates') == [0.1,0.25]
assert treatment_arch.get('input_denoising_channels') == 64
assert treatment_arch.get('input_denoising_blocks') == 2
assert treatment_arch.get('input_denoising_context_consistency_weight',0.0) == 0.0
for cfg in (treatment_config,control_config):
    assert cfg['global_batch_size']==64
    assert cfg['optimizer']=='adam_atan2'
    assert cfg['data_sampling_weights']==[0.8,0.15,0.05]
    assert cfg['data_sampling_weight_unit']=='example'

payload={
    'status':'pass',
    'shared_lineage_fields':list(shared),
    'source_checkpoint':str(source),
    'source_checkpoint_sha256':sha(source),
    'uninterrupted_from_start':True,
    'treatment':{
        'checkpoint':str(treatment_checkpoint),'sha256':treatment_sha,
        'bytes':treatment_checkpoint.stat().st_size,
        'input_denoising':True,
        'input_denoising_aux_weight':0.03,
        'input_denoising_feedback':False,
        'input_denoising_clean_probability':0.5,
        'input_denoising_mask_rates':[0.1,0.25],
    },
    'matched_control':{
        'checkpoint':str(control_checkpoint),'sha256':control_sha,
        'bytes':control_checkpoint.stat().st_size,
        'input_denoising':False,
    },
    'example_mixture':{
        'requested':[0.8,0.15,0.05],
        'per_batch':[51,10,3],
        'realized':[51/64,10/64,3/64],
    },
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_CHECKPOINT_AUDIT
  touch "$RUN_ROOT/CHECKPOINT_AUDIT_COMPLETE"
fi

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -f "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_VALIDATE'
import json, sys
from collections import Counter
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row

metrics_path = Path(sys.argv[1])
row = _row(metrics_path)
assert row['checkpoint'] == sys.argv[2]
assert row['step'] == int(sys.argv[3])
assert row['airv_views'] == int(sys.argv[4])
evaluator_dir = metrics_path.parent / 'evaluators' / 'ARC'
diagnostics = json.loads(
    (evaluator_dir / 'candidate_diagnostics.json').read_text()
)
submission = json.loads((evaluator_dir / 'submission.json').read_text())
queries = diagnostics['queries']
assert len(submission) == 220
assert len(queries) == 272
assert diagnostics['pass_Ks'] == [1, 2, 5, 10, int(sys.argv[4])]
query_counts = Counter(query['task_group'] for query in queries)
task_counts = {
    group: len(
        {query['task_name'] for query in queries if query['task_group'] == group}
    )
    for group in query_counts
}
assert query_counts == {'arc15_hard100': 100, 'arc2_full120': 172}
assert task_counts == {'arc15_hard100': 100, 'arc2_full120': 120}
assert {query['task_name'] for query in queries} == set(submission)
if (
    int(sys.argv[4]) == 128
    and __import__('os').environ['SAVE_VIEW_DIAGNOSTICS_SUPPORTED'] == 'true'
):
    view_diagnostics = json.loads(
        (evaluator_dir / 'view_diagnostics.json').read_text()
    )
    assert view_diagnostics['contains_query_labels'] is False
    assert view_diagnostics['ranking_applied'] is False
    assert view_diagnostics['record_count'] == len(view_diagnostics['records'])
    assert view_diagnostics['record_count'] >= 272
PY_VALIDATE
}

evaluate_one() {
  local stage="$1" arm="$2" config="$3" checkpoint="$4" step="$5" views="$6"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$stage/$arm/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then
    echo "[$(date -Is)] reusing eval stage=$stage arm=$arm AIRV-$views"
  else
    mkdir -p "$out"
    local -a eval_overrides=(
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
    )
    if test "$views" = 128 && \
      test "$SAVE_VIEW_DIAGNOSTICS_SUPPORTED" = true; then
      eval_overrides+=("+evaluators.0.save_view_diagnostics=true")
    fi
    env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "${eval_overrides[@]}"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
  local evaluator_dir="$out/step_$step/evaluators/ARC"
  local shape_report="$evaluator_dir/submission_shape_diagnostic.json"
  if test ! -s "$shape_report"; then
    "$PY" scripts/analyze_arc_submission.py \
      --submission "$evaluator_dir/submission.json" \
      --solutions "$data/test_puzzles.json" \
      --output "$shape_report"
  fi
  if test "$views" = 128; then
    if test -s "$evaluator_dir/view_diagnostics.json"; then
      local prefix_replay="$evaluator_dir/airv_prefix_replay.json"
      "$PY" scripts/replay_arc_airv_prefixes.py \
        --view-diagnostics "$evaluator_dir/view_diagnostics.json" \
        --candidate-diagnostics "$evaluator_dir/candidate_diagnostics.json" \
        --prefix-budgets 8 16 32 64 128 \
        --output "$prefix_replay"
    else
      echo "[$(date -Is)] AIRV-$views complete without optional raw-view prefix replay"
    fi
  fi
}

declare -A CONFIGS=(
  [source]="$BASE_CONFIG"
  [matched_control]="$BASE_CONFIG"
  [input_denoising_lite]="$TREATMENT_CONFIG"
  [input_denoising_lite_no_aux]="$TREATMENT_CONFIG"
  [input_denoising_lite_annealed_aux]="$TREATMENT_CONFIG"
  [input_denoising_lite_continued_aux]="$TREATMENT_CONFIG"
)
declare -A CHECKPOINTS=(
  [source]="$SOURCE"
  [matched_control]="$PRETRAIN_CKPT/matched_control/step_1650000"
  [input_denoising_lite]="$PRETRAIN_CKPT/input_denoising_lite/step_1650000"
  [input_denoising_lite_no_aux]="$PRETRAIN_CKPT/input_denoising_lite/step_1650000"
  [input_denoising_lite_annealed_aux]="$PRETRAIN_CKPT/input_denoising_lite/step_1650000"
  [input_denoising_lite_continued_aux]="$PRETRAIN_CKPT/input_denoising_lite/step_1650000"
)

for arm in source matched_control input_denoising_lite; do
  evaluate_one zero_shot "$arm" "${CONFIGS[$arm]}" "${CHECKPOINTS[$arm]}" \
    "$([[ "$arm" = source ]] && echo 1600000 || echo 1650000)" 32
done

# The causal treatment disables additional input reconstruction during TTT,
# isolating transfer from the requested 50k pretraining. The practical
# co-primary keeps it fixed for the first half of TTT and then anneals both
# corruption probability and auxiliary weight to zero at the endpoint. The
# fixed-auxiliary arm is retained as a train/inference-mismatch control.
for arm in matched_control input_denoising_lite_no_aux \
  input_denoising_lite_annealed_aux input_denoising_lite_continued_aux source; do
  out="$RUN_ROOT/ttt/$arm"
  adapted="$out/step_$TTT_STEPS"
  expected_aux=none
  expected_clean_probability=none
  expected_anneal_start=none
  expected_anneal_end=none
  ttt_overrides=()
  if test "$arm" = input_denoising_lite_no_aux; then
    expected_aux=0.0
    expected_clean_probability=1.0
    # Keep the appended module for strict checkpoint compatibility, but make
    # this branch an exact clean-input/output-denoising TTT objective. Merely
    # setting the auxiliary coefficient to zero would still corrupt half of
    # query inputs before the shared DRM forward.
    ttt_overrides+=(arch.input_denoising_aux_weight=0.0)
    ttt_overrides+=(arch.input_denoising_clean_probability=1.0)
  elif test "$arm" = input_denoising_lite_annealed_aux; then
    expected_aux=0.03
    expected_clean_probability=0.5
    expected_anneal_start=0.5
    expected_anneal_end=0.9
    ttt_overrides+=(arch.input_denoising_anneal_start_fraction=0.5)
    ttt_overrides+=(arch.input_denoising_anneal_end_fraction=0.9)
  elif test "$arm" = input_denoising_lite_continued_aux; then
    expected_aux=0.03
    expected_clean_probability=0.5
    expected_anneal_start=1.0
  fi
  mkdir -p "$out"
  if test ! -s "$adapted"; then
    echo "[$(date -Is)] dynamic-online TTT arm=$arm steps=$TTT_STEPS batch=$TTT_BATCH"
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u finetune_checkpoint.py --config-name "${CONFIGS[$arm]}" \
        --checkpoint "${CHECKPOINTS[$arm]}" --data-path "$TRAIN_DATA" \
        --output-dir "$out" --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" \
        --resume \
        --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.99 \
        --wandb-mode online --wandb-project arc2026-drm-conjoint-denoising-ttt \
        --wandb-run-name "drm_w2048_conjoint50k_${arm}_full_ttt100kex_20260808" \
        --wandb-run-id "drm-w2048-conjoint50k-${arm}-full-ttt100kex-20260808" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
        lr=3e-5 lr_min_ratio=1.0 lr_warmup_steps=400 \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
        "${ttt_overrides[@]}"
  fi
  "$PY" - "$out/finetune_report.json" "${CHECKPOINTS[$arm]}" \
    "$expected_aux" "$expected_clean_probability" "$expected_anneal_start" \
    "$expected_anneal_end" <<'PY_GUARD'
import json,sys
x=json.load(open(sys.argv[1])); cfg=x['adaptation']['config']
assert str(x['source']['checkpoint']) == sys.argv[2]
assert cfg['global_batch_size']==16 and cfg['lr']==3e-5 and cfg['lr_warmup_steps']==400
for key in ('augment_train','augment_dihedral','augment_color','augment_translate'):
    assert cfg[key] is True,(key,cfg[key])
if sys.argv[3] != 'none':
    assert cfg['arch']['input_denoising'] is True
    assert cfg['arch']['input_denoising_aux_weight']==float(sys.argv[3])
if sys.argv[4] != 'none':
    assert cfg['arch']['input_denoising_clean_probability']==float(sys.argv[4])
if sys.argv[5] != 'none':
    assert cfg['arch']['input_denoising_anneal_start_fraction']==float(sys.argv[5])
if sys.argv[6] != 'none':
    assert cfg['arch']['input_denoising_anneal_end_fraction']==float(sys.argv[6])
PY_GUARD
  if test "$arm" = input_denoising_lite_annealed_aux; then
    "$PY" scripts/audit_finetune_input_denoising_endpoint.py \
      --report "$out/finetune_report.json" \
      --output "$out/input_denoising_endpoint_audit.json" \
      --expected-step "$TTT_STEPS"
  elif test "$arm" = input_denoising_lite_continued_aux; then
    "$PY" scripts/audit_finetune_input_denoising_fixed_endpoint.py \
      --report "$out/finetune_report.json" \
      --output "$out/input_denoising_fixed_endpoint_audit.json" \
      --expected-step "$TTT_STEPS"
  fi
  evaluate_one post_ttt "$arm" "${CONFIGS[$arm]}" "$adapted" "$TTT_STEPS" 32
done

compare_shape_reports() {
  local stage="$1" control="$2" treatment="$3" views="$4"
  local control_step="$TTT_STEPS" treatment_step="$TTT_STEPS"
  if test "$stage" = zero_shot; then
    control_step=1650000
    treatment_step=1650000
    test "$control" = source && control_step=1600000
    test "$treatment" = source && treatment_step=1600000
  fi
  local control_report="$RUN_ROOT/evals/$stage/$control/airv$views/step_$control_step/evaluators/ARC/submission_shape_diagnostic.json"
  local treatment_report="$RUN_ROOT/evals/$stage/$treatment/airv$views/step_$treatment_step/evaluators/ARC/submission_shape_diagnostic.json"
  local output="$RUN_ROOT/analysis/paired_shape/${stage}_${treatment}_minus_${control}_airv${views}.json"
  if test -s "$output"; then
    echo "[$(date -Is)] reusing paired shape report $output"
    return
  fi
  "$PY" scripts/compare_arc_shape_diagnostics.py \
    --source "$control_report" --treatment "$treatment_report" \
    --output "$output" --bootstrap-samples 20000 --seed 20260810
}

compare_rank_reports() {
  local stage="$1" control="$2" treatment="$3" views="$4"
  local control_step="$TTT_STEPS" treatment_step="$TTT_STEPS"
  if test "$stage" = zero_shot; then
    control_step=1650000
    treatment_step=1650000
    test "$control" = source && control_step=1600000
    test "$treatment" = source && treatment_step=1600000
  fi
  local control_report="$RUN_ROOT/evals/$stage/$control/airv$views/step_$control_step/evaluators/ARC/candidate_diagnostics.json"
  local treatment_report="$RUN_ROOT/evals/$stage/$treatment/airv$views/step_$treatment_step/evaluators/ARC/candidate_diagnostics.json"
  local output="$RUN_ROOT/analysis/paired_ranks/${stage}_${treatment}_minus_${control}_airv${views}.json"
  if test -s "$output"; then
    echo "[$(date -Is)] reusing paired rank report $output"
    return
  fi
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$control_report" --treatment "$treatment_report" \
    --output "$output" --paired-samples 20000 --seed 20260810
}

# These gold-dependent paired diagnostics explain structural changes but never
# choose an arm or trigger AIRV-128.
compare_shape_reports zero_shot source matched_control 32
compare_shape_reports zero_shot source input_denoising_lite 32
compare_shape_reports zero_shot matched_control input_denoising_lite 32
compare_rank_reports zero_shot source matched_control 32
compare_rank_reports zero_shot source input_denoising_lite 32
compare_rank_reports zero_shot matched_control input_denoising_lite 32
for arm in input_denoising_lite_no_aux \
  input_denoising_lite_annealed_aux input_denoising_lite_continued_aux; do
  compare_shape_reports post_ttt matched_control "$arm" 32
  compare_rank_reports post_ttt matched_control "$arm" 32
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/'evals').glob('*/*/airv*/step_*/metrics.json')):
    rows.append(_row(p))
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
post={r['arm']:r for r in rows if r['stage']=='post_ttt' and r['airv_views']==32}
control=post['matched_control']; treatment=post['input_denoising_lite_no_aux']
annealed=post['input_denoising_lite_annealed_aux']
continued=post['input_denoising_lite_continued_aux']
def rank(r):
    a=r['arc2_full120']; b=r['arc15_hard100']
    return (a['pass@2'],b['pass@2'],a['pass@1'],b['pass@1'],a['pass@5'],b['pass@5'],r['cell_accuracy'])
qualifying=[name for name,row in (
    ('input_denoising_lite_no_aux',treatment),
    ('input_denoising_lite_annealed_aux',annealed),
) if rank(row)>rank(control)]
confirm=bool(qualifying)
(root/'airv128_decision.json').write_text(json.dumps({'run_confirmation':confirm,
    'causal_treatment':'input_denoising_lite_no_aux',
    'practical_treatment':'input_denoising_lite_annealed_aux',
    'fixed_aux_control':'input_denoising_lite_continued_aux',
    'criterion':'causal or annealed 50k treatment lexicographically improves ARC2 p2, ARC1.5 p2, p1, p5, then cell',
    'qualifying_treatments':qualifying,
    'control_rank':rank(control),'treatment_rank':rank(treatment),
    'annealed_aux_rank':rank(annealed),
    'continued_aux_rank':rank(continued)},indent=2)+'\n')
print(json.dumps({'rows':rows,'run_airv128_confirmation':confirm},indent=2))
PY_SUMMARY

RUN_CONFIRMATION="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["run_confirmation"] else "false")' "$RUN_ROOT/airv128_decision.json")"
if test "$RUN_CONFIRMATION" = true; then
  mapfile -t confirmation_arms < <(
    "$PY" - "$RUN_ROOT/airv128_decision.json" <<'PY_CONFIRMATION_ARMS'
import json, sys
decision = json.load(open(sys.argv[1]))
arms = [
    'matched_control',
    *decision['qualifying_treatments'],
    decision['fixed_aux_control'],
]
for arm in dict.fromkeys(arms):
    print(arm)
PY_CONFIRMATION_ARMS
  )
  for arm in "${confirmation_arms[@]}"; do
    evaluate_one post_ttt "$arm" "${CONFIGS[$arm]}" \
      "$RUN_ROOT/ttt/$arm/step_$TTT_STEPS" "$TTT_STEPS" 128
  done
  for arm in "${confirmation_arms[@]:1}"; do
    compare_shape_reports post_ttt matched_control "$arm" 128
    compare_rank_reports post_ttt matched_control "$arm" 128
  done
  "$PY" - "$RUN_ROOT" <<'PY_REFRESH'
import json,sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/'evals').glob('*/*/airv*/step_*/metrics.json')):
    rows.append(_row(p))
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
PY_REFRESH
fi

# Training-health telemetry is required for the combined result, but it is
# deliberately awaited only after all GPU work. W&B finalization can lag the
# checkpoint marker and must not leave the GH200 idle in that interval.
while ! test -f "$PRETRAIN_RUN/TRAINING_HEALTH_REPORTS_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched conjoint training-health reports"
  sleep 30
done
test -s "$PRETRAIN_RUN/analysis/matched_training_health_comparison.json"
cp "$PRETRAIN_RUN/analysis/matched_training_health_comparison.json" \
  "$RUN_ROOT/matched_training_health_comparison.json"
while ! test -f "$GEOMETRY_RUN/CONJOINT_UPDATE_GEOMETRY_1650K_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched conjoint update-geometry report"
  sleep 30
done
test -s "$GEOMETRY_RUN/common_step1650000.json"
cp "$GEOMETRY_RUN/common_step1650000.json" \
  "$RUN_ROOT/matched_update_geometry.json"

"$PY" scripts/summarize_conjoint_full_eval.py --run-root "$RUN_ROOT"
test -s "$RUN_ROOT/combined_summary.json"
test -s "$RUN_ROOT/combined_summary.md"
touch "$RUN_ROOT/CONJOINT_50K_FULL_EVAL_COMPLETE"
echo "[$(date -Is)] conjoint 50k full pre-TTT AIRV and post-TTT-100k-example evaluation complete"
