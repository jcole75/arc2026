#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
PYTHON_PACKAGES="${ROOT}/python-packages"
TRAINER="${ROOT}/repo/train_nvarc_qwen2b_taskid_continue.py"
EVALUATOR="${ROOT}/repo/nvarc_qwen_task_aug_embedding_lora_ttt.py"
EVAL_ANALYZER="${ROOT}/repo/analyze_nvarc_task_id_batch_frontier.py"
GATE_ANALYZER="${ROOT}/repo/analyze_nvarc_qwen2b_short_gate.py"
RUNNER="${ROOT}/repo/run_gh200_nvarc_qwen2b_taskid_short_gate.sh"
SHORT_VERIFIER="${ROOT}/repo/verify_nvarc_qwen2b_taskid_short_gate.py"
SHARED_CONTRACT_VERIFIER="${ROOT}/repo/verify_nvarc_qwen2b_taskid_long_continue.py"
MODEL="${ROOT}/model/step17800-bfloat16"
MODEL_MANIFEST="${MODEL}/SHA256_MANIFEST.json"
DATA_GLOB="${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/data/train/*.parquet"
DATA_INDEX="${ROOT}/data_index_first24.json"
DATASET_CACHE="${ROOT}/cache/datasets"
MEMORY_ANALYSIS="${ROOT}/runs/memory_frontier_first24/analysis.json"
LR_ROOT_GLOB="${ROOT}/runs/lr_frontier_b*_s100_first24"
LOCAL_ID_STOP_ROOT="${ROOT}/receipts/local_id_stop"
LOCAL_ID_STOP_SELECTION="${LOCAL_ID_STOP_ROOT}/selection.json"
LOCAL_ID_STOP_VERIFICATION="${LOCAL_ID_STOP_ROOT}/verification.json"
LOCAL_ID_STOP_STAGED="${LOCAL_ID_STOP_ROOT}/LOCAL_ID_STOP_STAGED"
CHALLENGES="${ROOT}/eval_data/hard100_challenges.json"
SOLUTIONS="${ROOT}/eval_data/hard100_solutions.json"
TASKS=task_5,task_7,task_20,task_24,task_30

while ! compgen -G "${LR_ROOT_GLOB}/LR_PROBES_COMPLETE" >/dev/null; do
  sleep 30
done
while [[ ! -f "${LOCAL_ID_STOP_STAGED}" ]]; do
  sleep 30
done
lr_root="$(dirname "$(compgen -G "${LR_ROOT_GLOB}/LR_PROBES_COMPLETE" | sort | tail -n 1)")"
batch_size="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch_size"])' "${MEMORY_ANALYSIS}")"
read -r model_lr id_lr < <(
  "${PYTHON}" -c 'import json,sys; s=json.load(open(sys.argv[1]))["selection"]; print(s["model_learning_rate"],s["best_id_learning_rate"])' "${lr_root}/analysis.json"
)
read -r local_factorized_prompt_lr local_factorized_prompt_steps < <(
  "${PYTHON}" -c '
import json,sys
arm=json.load(open(sys.argv[1]))["best_factorized_id"]
print(arm["prompt_learning_rate"],arm["prompt_steps"])
' "${LOCAL_ID_STOP_SELECTION}"
)
if [[ -z "${batch_size}" || -z "${model_lr}" || -z "${id_lr}" || -z "${local_factorized_prompt_steps}" ]]; then
  echo "Short gate lacks a batch/LR selection" >&2
  exit 2
fi

GATE_ROOT="${ROOT}/runs/short_gate_b${batch_size}_s500"
TRAIN_ROOT="${GATE_ROOT}/train"
EVAL_ROOT="${GATE_ROOT}/eval_hard5_ttt64_airv16"
mkdir -p "${TRAIN_ROOT}" "${EVAL_ROOT}"
exec >> "${GATE_ROOT}/driver.log" 2>&1

export GATE_ROOT ROOT TRAINER EVALUATOR EVAL_ANALYZER GATE_ANALYZER RUNNER SHORT_VERIFIER SHARED_CONTRACT_VERIFIER MODEL MODEL_MANIFEST DATA_INDEX MEMORY_ANALYSIS
export lr_root batch_size model_lr id_lr CHALLENGES TASKS LOCAL_ID_STOP_SELECTION LOCAL_ID_STOP_VERIFICATION
export -n SOLUTIONS
export local_factorized_prompt_lr local_factorized_prompt_steps
"${PYTHON}" -c '
import hashlib, json, os
from pathlib import Path

def digest(value):
    h = hashlib.sha256()
    with Path(value).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

receipt = {
    "schema": "nvarc_qwen2b_taskid_short_gate_v1",
    "base_model": os.environ["MODEL"],
    "base_model_manifest": os.environ["MODEL_MANIFEST"],
    "base_model_manifest_sha256": digest(os.environ["MODEL_MANIFEST"]),
    "data_index": os.environ["DATA_INDEX"],
    "data_index_sha256": digest(os.environ["DATA_INDEX"]),
    "memory_analysis": os.environ["MEMORY_ANALYSIS"],
    "memory_analysis_sha256": digest(os.environ["MEMORY_ANALYSIS"]),
    "lr_analysis": str(Path(os.environ["lr_root"]) / "analysis.json"),
    "lr_analysis_sha256": digest(Path(os.environ["lr_root"]) / "analysis.json"),
    "selected_batch_size": int(os.environ["batch_size"]),
    "selected_model_learning_rate": float(os.environ["model_lr"]),
    "selected_id_learning_rate": float(os.environ["id_lr"]),
    "local_id_stop_selection": os.environ["LOCAL_ID_STOP_SELECTION"],
    "local_id_stop_selection_sha256": digest(os.environ["LOCAL_ID_STOP_SELECTION"]),
    "local_id_stop_verification": os.environ["LOCAL_ID_STOP_VERIFICATION"],
    "local_id_stop_verification_sha256": digest(os.environ["LOCAL_ID_STOP_VERIFICATION"]),
    "local_factorized_prompt_learning_rate": float(os.environ["local_factorized_prompt_lr"]),
    "local_factorized_prompt_steps": int(os.environ["local_factorized_prompt_steps"]),
    "train_steps_per_arm": 500,
    "pairs_per_task_augmentation_instance": 4,
    "trainer_sha256": digest(os.environ["TRAINER"]),
    "evaluator_sha256": digest(os.environ["EVALUATOR"]),
    "eval_analyzer_sha256": digest(os.environ["EVAL_ANALYZER"]),
    "gate_analyzer_sha256": digest(os.environ["GATE_ANALYZER"]),
    "runner_sha256": digest(os.environ["RUNNER"]),
    "short_verifier_sha256": digest(os.environ["SHORT_VERIFIER"]),
    "shared_contract_verifier_sha256": digest(os.environ["SHARED_CONTRACT_VERIFIER"]),
    "challenges_sha256": digest(os.environ["CHALLENGES"]),
    "solutions_withheld_until_each_submission_is_finalized": True,
    "evaluator_processes_receive_solutions": False,
    "evaluator_solution_environment_variable_unset": True,
    "solutions_opened_after_all_submissions_are_finalized": True,
    "task_ids": os.environ["TASKS"].split(","),
    "private_test_conditioning_contract": "reuse projection only; fresh zero-initialized task and task-view IDs",
}
path = Path(os.environ["GATE_ROOT"]) / "config.json"
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
temporary.replace(path)
'

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

train_arm() {
  local mode=$1
  local output="${TRAIN_ROOT}/${mode}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed short-train arm ${mode}"
    return 0
  fi
  echo "Starting short-train ${mode} at $(date --iso-8601=seconds)"
  env \
    HF_HOME="${ROOT}/cache/huggingface" \
    HF_HUB_CACHE="${ROOT}/cache/huggingface/hub" \
    HF_DATASETS_CACHE="${DATASET_CACHE}" \
    TRANSFORMERS_CACHE="${ROOT}/cache/huggingface/transformers" \
    TORCH_HOME="${ROOT}/cache/torch" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${TRAINER}" \
      --model "${MODEL}" \
      --data-glob "${DATA_GLOB}" \
      --max-data-files 24 \
      --data-index "${DATA_INDEX}" \
      --dataset-cache "${DATASET_CACHE}" \
      --run-dir "${output}" \
      --mode "${mode}" \
      --steps 500 \
      --batch-size "${batch_size}" \
      --pairs-per-instance 4 \
      --model-learning-rate "${model_lr}" \
      --task-learning-rate "${id_lr}" \
      --view-learning-rate "${id_lr}" \
      --virtual-tokens 1 \
      --id-dim 64 \
      --max-length 2048 \
      --warmup-steps 25 \
      --gradient-checkpointing \
      --seed 42 \
      --log-every 25
  local status=$?
  if (( status != 0 )); then
    echo "Short-train ${mode} failed with status ${status}" >&2
    exit "${status}"
  fi
}

train_arm none
train_arm factorized
touch "${TRAIN_ROOT}/SHORT_TRAIN_COMPLETE"

eval_arm() {
  local label=$1
  local model=$2
  shift 2
  local output="${EVAL_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed short-eval arm ${label}"
    return 0
  fi
  echo "Starting short-eval ${label} at $(date --iso-8601=seconds)"
  env \
    -u SOLUTIONS \
    PYTHONPATH="${PYTHON_PACKAGES}" \
    HF_HOME="${ROOT}/cache/huggingface" \
    TRANSFORMERS_CACHE="${ROOT}/cache/huggingface/transformers" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" \
      --model "${model}" \
      --challenges "${CHALLENGES}" \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --mode factorized \
      --injection additive \
      --views 16 \
      --virtual-tokens 1 \
      --steps 64 \
      --train-examples 64 \
      --train-batch-size 1 \
      --decode-batch-size 16 \
      --prompt-learning-rate 1e-4 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "$@"
}

eval_arm original_no_id "${MODEL}" --disable-prompt
eval_arm continued_no_id "${TRAIN_ROOT}/none/final_model" --disable-prompt
eval_arm continued_factorized_model_no_id \
  "${TRAIN_ROOT}/factorized/final_model" --disable-prompt
eval_arm continued_factorized_direct_ids_full64 \
  "${TRAIN_ROOT}/factorized/final_model"
eval_arm continued_factorized_local_stop_fresh_ids \
  "${TRAIN_ROOT}/factorized/final_model" \
  --conditioning-checkpoint "${TRAIN_ROOT}/factorized/conditioning_projection.pt" \
  --prompt-learning-rate "${local_factorized_prompt_lr}" \
  --prompt-steps "${local_factorized_prompt_steps}"
eval_arm continued_factorized_full64_fresh_ids \
  "${TRAIN_ROOT}/factorized/final_model" \
  --conditioning-checkpoint "${TRAIN_ROOT}/factorized/conditioning_projection.pt"

# Direct speedup gate: every arm still sees only 64 examples/task.  Batch 16
# therefore gets four optimizer updates; LR-scaled arms test whether those four
# larger, lower-variance updates can retain the batch-1 solve quality.
eval_arm continued_no_id_b16_base_lr \
  "${TRAIN_ROOT}/none/final_model" \
  --disable-prompt --train-batch-size 16
eval_arm continued_factorized_b16_base_lr_fresh_ids \
  "${TRAIN_ROOT}/factorized/final_model" \
  --conditioning-checkpoint "${TRAIN_ROOT}/factorized/conditioning_projection.pt" \
  --train-batch-size 16 --prompt-steps "${local_factorized_prompt_steps}"
eval_arm continued_no_id_b16_linear_lr \
  "${TRAIN_ROOT}/none/final_model" \
  --disable-prompt --train-batch-size 16 --lora-learning-rate 8e-4
eval_arm continued_factorized_b16_linear_lr_fresh_ids \
  "${TRAIN_ROOT}/factorized/final_model" \
  --conditioning-checkpoint "${TRAIN_ROOT}/factorized/conditioning_projection.pt" \
  --train-batch-size 16 --prompt-learning-rate 1.6e-3 --lora-learning-rate 8e-4 \
  --prompt-steps "${local_factorized_prompt_steps}"
eval_arm continued_factorized_b16_fast_id_fresh_ids \
  "${TRAIN_ROOT}/factorized/final_model" \
  --conditioning-checkpoint "${TRAIN_ROOT}/factorized/conditioning_projection.pt" \
  --train-batch-size 16 --prompt-learning-rate 1e-2 --lora-learning-rate 8e-4 \
  --prompt-steps "${local_factorized_prompt_steps}"

touch "${EVAL_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${EVAL_ANALYZER}" \
  --run-root "${EVAL_ROOT}" \
  --solutions "${SOLUTIONS}" \
  --require-prediction-only
"${PYTHON}" "${GATE_ANALYZER}" --analysis "${EVAL_ROOT}/analysis.json" --output "${GATE_ROOT}/selection.json"
touch "${GATE_ROOT}/SHORT_GATE_COMPLETE"
echo "Short downstream gate complete at $(date --iso-8601=seconds)"
