#!/usr/bin/env bash
set -Eeuo pipefail

BUNDLE="${VERIFIER_EVAL_BUNDLE:-/home/ubuntu/arc2026-staged/w512-conjoint-verifier-eval8-v2-20260830}"
ROOT="$BUNDLE/drm"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
TRAIN_ROOT="${VERIFIER_TRAIN_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_gh200a_20260830}"
CHECKPOINT_STEP="${VERIFIER_CHECKPOINT_STEP:-5000}"
CHECKPOINT="$TRAIN_ROOT/checkpoints/step_$CHECKPOINT_STEP"
CHECKPOINT_SHA="${VERIFIER_CHECKPOINT_SHA:-606dedd4bb8c7b19e1679045c657ecab61e2cc4749cb24a07bfdca9e0c3158e1}"
RUN_ROOT="${VERIFIER_EVAL_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_independent8_eval_v2_gh200a_20260830}"
RANKING="$RUN_ROOT/ranking"
BANK="$BUNDLE/inputs/candidate_bank.json"
CHALLENGES="$BUNDLE/inputs/challenges.json"
PANEL="$BUNDLE/inputs/panel.json"
BANK_SHA="${VERIFIER_BANK_SHA:-c2c650b763382f00237757aa22e1d2a6d09d5642ca1996c7625f3e02cbb4bc9c}"
CHALLENGE_SHA=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
PANEL_SHA="${VERIFIER_PANEL_SHA:-440ebe4a7a234afad3cc362aec3ab6e07db4df3ee2d84f690ad9352df6a9ae4b}"
PANEL_KEY="${VERIFIER_PANEL_KEY:-dev_task_ids}"

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
fail() {
  mkdir -p "$RUN_ROOT"
  printf 'failed_at=%s\nmessage=%s\n' "$(date -Is)" "$*" >"$RUN_ROOT/FAILED"
  exit 1
}
trap 'rc=$?; if (( rc != 0 )); then mkdir -p "$RUN_ROOT"; printf "failed_at=%s\nrc=%s\n" "$(date -Is)" "$rc" >"$RUN_ROOT/FAILED"; fi' EXIT

[[ "$(id -un)" == ubuntu ]]
[[ -s "$BUNDLE/SHA256SUMS" && -s "$TRAIN_ROOT/SHA256SUMS" ]]
(cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS)
(cd "$TRAIN_ROOT" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$TRAIN_ROOT/TRAINING_COMPLETE" && -f "$TRAIN_ROOT/TRAINING_AUDIT_COMPLETE" ]]
[[ -s "$TRAIN_ROOT/checkpoint_audit.json" && -s "$CHECKPOINT" ]]
[[ "$CHECKPOINT_STEP" =~ ^[1-9][0-9]*$ ]]
[[ "$CHECKPOINT" == "$TRAIN_ROOT/checkpoints/step_$CHECKPOINT_STEP" ]]
echo "$CHECKPOINT_SHA  $CHECKPOINT" | sha256sum -c --quiet
echo "$BANK_SHA  $BANK" | sha256sum -c --quiet
echo "$CHALLENGE_SHA  $CHALLENGES" | sha256sum -c --quiet
echo "$PANEL_SHA  $PANEL" | sha256sum -c --quiet
[[ ! -e "$RUN_ROOT/EVALUATION_COMPLETE" && ! -e "$RANKING" ]]

"$PY" - "$TRAIN_ROOT/checkpoint_audit.json" "$CHECKPOINT" "$CHECKPOINT_STEP" "$CHECKPOINT_SHA" "$BANK" "$CHALLENGES" "$PANEL" "$PANEL_KEY" <<'PY_PREFLIGHT'
import hashlib,json,sys
from pathlib import Path
audit_path=Path(sys.argv[1])
checkpoint=Path(sys.argv[2])
checkpoint_step=int(sys.argv[3])
checkpoint_sha=sys.argv[4]
bank_path,challenges_path,panel_path=map(Path,sys.argv[5:8])
panel_key=sys.argv[8]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
audit=json.loads(audit_path.read_text())
bank=json.loads(bank_path.read_text())
panel=json.loads(panel_path.read_text())
challenges=json.loads(challenges_path.read_text())
assert audit['status']=='pass'
assert audit['fresh_stage_step'] in {1000,2000,3000,4000,5000}
assert audit['generator_and_support_bit_identical'] is True
assert audit['test_query_labels_used'] is False
assert checkpoint_step in {1000,2000,3000,4000,5000}
assert checkpoint_step <= audit['fresh_stage_step']
assert checkpoint.name==f'step_{checkpoint_step}'
assert checkpoint_sha==sha(checkpoint)
if checkpoint_step==audit['fresh_stage_step']:
    assert audit['final_checkpoint_sha256']==checkpoint_sha
assert bank['selection_used_solution_labels'] is False
assert bank['solutions_present'] is False
assert bank['challenge_sha256']==sha(challenges_path)
assert bank['panel_sha256']==sha(panel_path)
assert bank['task_ids']==panel[panel_key]
assert set(bank['task_ids']) <= set(challenges)
assert bank['task_count']==len(bank['task_ids'])
assert bank['query_count']==sum(len(challenges[task_id]['test']) for task_id in bank['task_ids'])
assert panel['selection_used_solution_labels'] is False
assert panel['selection_used_opsd_dev8_labels'] is False
PY_PREFLIGHT

if find "$BUNDLE/inputs" -maxdepth 1 -type f -iname '*solution*' -print -quit | grep -q .; then
  fail 'solution artifact present in label-safe ranking bundle'
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  fail 'GPU already has a compute owner at verifier evaluation launch'
fi

mkdir -p "$RUN_ROOT"
cp "$BANK" "$RUN_ROOT/candidate_bank.json"
cp "$PANEL" "$RUN_ROOT/panel.json"
cp "$TRAIN_ROOT/checkpoint_audit.json" "$RUN_ROOT/training_checkpoint_audit.json"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$PY" -m pytest -q tests/test_candidate_input_verifier_eval.py tests/test_input_denoising_adapter.py \
  >"$RUN_ROOT/tests.log"
"$PY" -m py_compile scripts/evaluate_candidate_input_verifier.py \
  models/input_denoising_adapter.py models/recursive_reasoning/rm.py models/losses.py

"$PY" - "$RUN_ROOT/plan.json" "$CHECKPOINT" "$BANK" "$CHALLENGES" "$PANEL" "$ROOT/scripts/evaluate_candidate_input_verifier.py" <<'PY_PLAN'
import hashlib,json,sys,time
from pathlib import Path
out,checkpoint,bank,challenges,panel,evaluator=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
bank_payload=json.loads(bank.read_text())
payload={
 'format_version':1,
 'protocol':'w512-candidate-conditioned-conjoint-input-output-reconstruction-ranking-v3',
 'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
 'selection_used_solution_labels':False,
 'solutions_present_in_ranking_bundle':False,
 'task_count':bank_payload['task_count'],'query_count':bank_payload['query_count'],
 'mask_rates':[0.25,0.5,0.75,1.0],'mask_seed':20260830,
 'checkpoint_step':int(checkpoint.name.rsplit('_',1)[1]),
 'checkpoint_sha256':sha(checkpoint),
 'candidate_bank_sha256':sha(bank),
 'challenge_sha256':sha(challenges),
 'panel_sha256':sha(panel),
 'evaluator_sha256':sha(evaluator),
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_PLAN

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader >"$RUN_ROOT/gpu_start.txt"
touch "$RUN_ROOT/EVALUATION_STARTED"
say 'starting label-safe conjoint candidate ranking; no query solutions are mounted'
"$PY" scripts/evaluate_candidate_input_verifier.py \
  --checkpoint "$CHECKPOINT" \
  --candidate-bank "$BANK" \
  --challenges "$CHALLENGES" \
  --output-dir "$RANKING" \
  --mask-rates 0.25,0.50,0.75,1.00 \
  --seed 20260830 \
  2>&1 | tee "$RUN_ROOT/evaluation.log"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader >"$RUN_ROOT/gpu_terminal.txt"

"$PY" - "$RANKING/RANKING_RECEIPT.json" "$RANKING/ranked_submission.json" "$RANKING/ranking_details.json" "$BANK" <<'PY_RECEIPT'
import hashlib,json,sys
from pathlib import Path
receipt_path,submission,details,bank=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
r=json.loads(receipt_path.read_text())
bank_payload=json.loads(bank.read_text())
assert r['status']=='ranking_frozen_without_query_labels'
assert r['selection_used_solution_labels'] is False
assert r['task_count']==bank_payload['task_count'] and r['query_count']==bank_payload['query_count']
assert r['candidate_bank_sha256']==sha(bank)
assert r['ranked_submission_sha256']==sha(submission)
assert r['ranking_details_sha256']==sha(details)
PY_RECEIPT

touch "$RUN_ROOT/EVALUATION_COMPLETE"
(
  cd "$RUN_ROOT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
touch "$RUN_ROOT/EVALUATION_AUDIT_COMPLETE"
trap - EXIT
say "label-safe conjoint ranking frozen at $RANKING"
