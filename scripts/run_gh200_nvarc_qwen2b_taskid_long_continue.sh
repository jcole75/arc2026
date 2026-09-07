#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
PYTHON_PACKAGES="${ROOT}/python-packages"
TRAINER="${ROOT}/repo/train_nvarc_qwen2b_taskid_continue.py"
EVALUATOR="${ROOT}/repo/nvarc_qwen_task_aug_embedding_lora_ttt.py"
EVAL_ANALYZER="${ROOT}/repo/analyze_nvarc_task_id_batch_frontier.py"
RUNNER="${ROOT}/repo/run_gh200_nvarc_qwen2b_taskid_long_continue.sh"
LONG_VERIFIER="${ROOT}/repo/verify_nvarc_qwen2b_taskid_long_continue.py"
MODEL="${ROOT}/model/step17800-bfloat16"
MODEL_MANIFEST="${MODEL}/SHA256_MANIFEST.json"
DATA_GLOB="${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/data/train/*.parquet"
DATA_INDEX="${ROOT}/data_index_all32.json"
DATASET_CACHE="${ROOT}/cache/datasets"
DATASET_ROOT="${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf"
MEMORY_ANALYSIS="${ROOT}/runs/memory_frontier_first24/analysis.json"
LR_ROOT_GLOB="${ROOT}/runs/lr_frontier_b*_s100_first24"
SHORT_ROOT_GLOB="${ROOT}/runs/short_gate_b*_s500"
SHORT_VERIFY_GLOB="${SHORT_ROOT_GLOB}/verification/VERIFY_COMPLETE"
CHALLENGES="${DATASET_ROOT}/eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="${DATASET_ROOT}/eval_holdout30/arc-agi-2_evaluation_holdout30_solutions.json"
RETENTION_PANEL_ROOT="${ROOT}/data/pretraining_seen_task_pair_holdout30_s5000_audit5000"
RETENTION_CHALLENGES="${RETENTION_PANEL_ROOT}/seen_task_heldout_pair_challenges.json"
RETENTION_SOLUTIONS="${RETENTION_PANEL_ROOT}/seen_task_heldout_pair_solutions.json"
RETENTION_PANEL_RECEIPT="${RETENTION_PANEL_ROOT}/panel_receipt.json"
RETENTION_PANEL_VERIFICATION="${RETENTION_PANEL_ROOT}/panel_verification.json"
HOLDOUT_MANIFEST="${DATASET_ROOT}/eval_holdout30/manifest.json"
DATASET_MANIFEST="${DATASET_ROOT}/manifest.json"
STEPS=5000
DECODE_BATCH=64
TASKS="$(${PYTHON} -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))))' "${CHALLENGES}")"
RETENTION_TASKS="$(${PYTHON} -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))))' "${RETENTION_CHALLENGES}")"
HOLDOUT_SUPPORT_COUNTS="$(${PYTHON} -c '
import json,sys
x=json.load(open(sys.argv[1]))
counts={task_id:len(task["train"]) for task_id,task in sorted(x.items())}
assert counts and all(1 <= count <= 64 for count in counts.values())
print(json.dumps(counts,sort_keys=True,separators=(",",":")))
' "${CHALLENGES}")"

while ! compgen -G "${SHORT_VERIFY_GLOB}" >/dev/null; do
  sleep 30
done
short_root="$(dirname "$(dirname "$(compgen -G "${SHORT_VERIFY_GLOB}" | sort | tail -n 1)")")"
selection="${short_root}/selection.json"
"${PYTHON}" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "complete"' "${selection}"

batch_size="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch_size"])' "${MEMORY_ANALYSIS}")"
lr_root="$(dirname "$(compgen -G "${LR_ROOT_GLOB}/LR_PROBES_COMPLETE" | sort | tail -n 1)")"
read -r model_lr id_lr < <(
  "${PYTHON}" -c 'import json,sys; s=json.load(open(sys.argv[1]))["selection"]; print(s["model_learning_rate"],s["best_id_learning_rate"])' "${lr_root}/analysis.json"
)
read -r no_id_lora_lr factorized_lora_lr factorized_prompt_lr factorized_prompt_steps < <(
  "${PYTHON}" -c '
import json,sys
s=json.load(open(sys.argv[1]))
n=s["selected_batch16_no_id"]
f=s["selected_batch16_factorized"]
if n is None or f is None: raise SystemExit("short gate lacks no-ID or factorized batch-16 selection")
print(n["lora_learning_rate"],f["lora_learning_rate"],f["prompt_learning_rate"],f["prompt_steps"] or 64)
' "${selection}"
)
read -r factorized_b1_lora_lr factorized_b1_prompt_lr factorized_b1_prompt_steps < <(
  "${PYTHON}" -c '
import json,sys
f=json.load(open(sys.argv[1]))["selected_batch1_factorized_projection"]
if f is None: raise SystemExit("short gate lacks factorized batch-1 selection")
print(f["lora_learning_rate"],f["prompt_learning_rate"],f["prompt_steps"] or 64)
' "${selection}"
)

RUN_ROOT="${ROOT}/runs/long_continue_b${batch_size}_s${STEPS}_all32"
TRAIN_ROOT="${RUN_ROOT}/train"
EVAL_ROOT="${RUN_ROOT}/arc2_holdout30_ttt64_airv128"
RETENTION_ROOT="${RUN_ROOT}/pretraining_seen_task_holdout30_airv128"
NO_ID_LAUNCH_CONFIG="${RUN_ROOT}/config.no_id_launch.json"
mkdir -p "${TRAIN_ROOT}" "${EVAL_ROOT}" "${RETENTION_ROOT}"
exec >> "${RUN_ROOT}/driver.log" 2>&1

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

export RUN_ROOT ROOT TRAINER EVALUATOR EVAL_ANALYZER RUNNER LONG_VERIFIER MODEL MODEL_MANIFEST DATA_INDEX MEMORY_ANALYSIS
export lr_root short_root selection batch_size model_lr id_lr no_id_lora_lr
export factorized_lora_lr factorized_prompt_lr factorized_prompt_steps
export factorized_b1_lora_lr factorized_b1_prompt_lr factorized_b1_prompt_steps
export CHALLENGES HOLDOUT_MANIFEST DATASET_MANIFEST TASKS STEPS DECODE_BATCH HOLDOUT_SUPPORT_COUNTS
export RETENTION_CHALLENGES RETENTION_PANEL_RECEIPT RETENTION_PANEL_VERIFICATION RETENTION_TASKS
export NO_ID_LAUNCH_CONFIG
export -n SOLUTIONS
"${PYTHON}" -c '
import hashlib, json, os
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

keys=("TRAINER","EVALUATOR","EVAL_ANALYZER","RUNNER","LONG_VERIFIER","MODEL_MANIFEST","MEMORY_ANALYSIS","selection","CHALLENGES","HOLDOUT_MANIFEST","DATASET_MANIFEST","RETENTION_CHALLENGES","RETENTION_PANEL_RECEIPT","RETENTION_PANEL_VERIFICATION")
prior_path=Path(os.environ["NO_ID_LAUNCH_CONFIG"])
if prior_path.is_file():
    prior=json.loads(prior_path.read_text())
    prior_runner=prior["input_hashes"]["RUNNER"]["sha256"]
    prior_verifier=prior["input_hashes"]["LONG_VERIFIER"]["sha256"]
    prior_path_value=str(prior_path)
    prior_sha=digest(prior_path)
else:
    prior_runner=digest(os.environ["RUNNER"])
    prior_verifier=digest(os.environ["LONG_VERIFIER"])
    prior_path_value=None
    prior_sha=None
receipt={
    "schema":"nvarc_qwen2b_taskid_long_continue_v1",
    "base_model":os.environ["MODEL"],
    "train_steps_per_arm":int(os.environ["STEPS"]),
    "matched_physical_batch_size":int(os.environ["batch_size"]),
    "evaluation_decode_batch_size":int(os.environ["DECODE_BATCH"]),
    "pairs_per_task_augmentation_instance":4,
    "model_learning_rate":float(os.environ["model_lr"]),
    "id_learning_rate":float(os.environ["id_lr"]),
    "confirm_task_ids":os.environ["TASKS"].split(","),
    "evaluation_panel":"bundled ARC-2 holdout30 excluded from rebuilt-v2 generation",
    "zero_support_evaluation_panel":"pretraining-seen task families and sampled augmentation rows with different exact pairs absent from the sampled 5000-step stream",
    "zero_support_task_ids":os.environ["RETENTION_TASKS"].split(","),
    "evaluation_arms":[
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
    ],
    "holdout30_ttt_arms":[],
    "retention_zero_support_arms":[
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
    ],
    "final_holdout_evaluation_mode":"deferred_groupwise_independent_horizons_v1",
    "holdout30_evaluation_contract":"deferred until independently bracketed no-ID and fresh-ID development horizons are frozen; final predictions use every visible support pair, fresh test-task IDs, input-board-only AIRV128 decoding, and prediction-first host-side scoring",
    "deferred_holdout_runner":"run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh",
    "holdout30_support_pair_counts":json.loads(os.environ["HOLDOUT_SUPPORT_COUNTS"]),
    "holdout30_support_coverage_preflight":"64-example deterministic pair-major stream covers every provided support pair",
    "zero_support_contract":"no visible support pairs, no support examples consumed, and zero optimizer updates",
    "dev_selected_batch16_no_id_lora_lr":float(os.environ["no_id_lora_lr"]),
    "dev_selected_batch16_factorized_lora_lr":float(os.environ["factorized_lora_lr"]),
    "dev_selected_batch16_factorized_prompt_lr":float(os.environ["factorized_prompt_lr"]),
    "dev_selected_batch16_factorized_prompt_steps":int(os.environ["factorized_prompt_steps"]),
    "dev_selected_batch1_factorized_lora_lr":float(os.environ["factorized_b1_lora_lr"]),
    "dev_selected_batch1_factorized_prompt_lr":float(os.environ["factorized_b1_prompt_lr"]),
    "dev_selected_batch1_factorized_prompt_steps":int(os.environ["factorized_b1_prompt_steps"]),
    "private_test_contract":"input-only prompt; demonstrations-only TTT when enabled; projection-only reuse; fresh zero task/task-view IDs",
    "solutions_withheld_until_each_submission_is_finalized":True,
    "evaluator_processes_receive_solutions":False,
    "evaluator_solution_environment_variable_unset":True,
    "solutions_opened_after_all_submissions_are_finalized":True,
    "phase_provenance":{
        "transition_recorded_before_labels_opened":True,
        "no_id_training":{
            "launch_config_path":prior_path_value,
            "launch_config_sha256":prior_sha,
            "runner_sha256":prior_runner,
            "verifier_sha256":prior_verifier,
        },
        "factorized_training_and_evaluation":{
            "runner_sha256":digest(os.environ["RUNNER"]),
            "verifier_sha256":digest(os.environ["LONG_VERIFIER"]),
        },
        "contract":"no-ID was launched by the preserved original receipt; factorized training and all evaluations use the current frozen runner/verifier",
    },
    "input_hashes":{key:{"path":os.environ[key],"sha256":digest(os.environ[key])} for key in keys},
}
p=Path(os.environ["RUN_ROOT"])/"config.json"
t=p.with_name(p.name+".tmp")
t.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
t.replace(p)
'

train_arm() {
  local mode=$1
  local output="${TRAIN_ROOT}/${mode}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed long-train arm ${mode}"
    return 0
  fi
  local resume_args=()
  if [[ -f "${output}/latest_checkpoint.json" ]]; then
    resume_args=(--resume)
  fi
  echo "Starting long-train ${mode} at $(date --iso-8601=seconds)${resume_args:+ with resume}"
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
      --data-index "${DATA_INDEX}" \
      --dataset-cache "${DATASET_CACHE}" \
      --run-dir "${output}" \
      --mode "${mode}" \
      --steps "${STEPS}" \
      --batch-size "${batch_size}" \
      --pairs-per-instance 4 \
      --model-learning-rate "${model_lr}" \
      --task-learning-rate "${id_lr}" \
      --view-learning-rate "${id_lr}" \
      --virtual-tokens 1 \
      --id-dim 64 \
      --max-length 2048 \
      --warmup-steps 250 \
      --gradient-checkpointing \
      --checkpoint-every 500 \
      --seed 42 \
      --log-every 25 \
      "${resume_args[@]}"
}

train_arm none
train_arm factorized
touch "${TRAIN_ROOT}/LONG_TRAIN_COMPLETE"

eval_arm() {
  local label=$1
  local model=$2
  local train_batch=$3
  local prompt_lr=$4
  local lora_lr=$5
  shift 5
  local output="${EVAL_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed confirm arm ${label}"
    return 0
  fi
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
      --views 128 \
      --virtual-tokens 1 \
      --steps 64 \
      --train-examples 64 \
      --train-batch-size "${train_batch}" \
      --decode-batch-size "${DECODE_BATCH}" \
      --prompt-learning-rate "${prompt_lr}" \
      --lora-learning-rate "${lora_lr}" \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 920 \
      --seed 42 \
      --log-every 16 \
      "$@"
}

eval_zero_support_arm() {
  local label=$1
  local model=$2
  local output="${RETENTION_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed zero-support arm ${label}"
    return 0
  fi
  env \
    -u SOLUTIONS \
    PYTHONPATH="${PYTHON_PACKAGES}" \
    HF_HOME="${ROOT}/cache/huggingface" \
    TRANSFORMERS_CACHE="${ROOT}/cache/huggingface/transformers" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" \
      --model "${model}" \
      --challenges "${RETENTION_CHALLENGES}" \
      --run-dir "${output}" \
      --task-ids "${RETENTION_TASKS}" \
      --mode factorized \
      --injection additive \
      --views 128 \
      --virtual-tokens 1 \
      --steps 0 \
      --train-batch-size 1 \
      --decode-batch-size "${DECODE_BATCH}" \
      --prompt-learning-rate 1e-4 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 920 \
      --seed 42 \
      --log-every 16 \
      --disable-prompt
}

eval_zero_support_arm original_no_id_zero_support "${MODEL}"
eval_zero_support_arm continued_no_id_zero_support "${TRAIN_ROOT}/none/final_model"
eval_zero_support_arm continued_factorized_model_no_id_zero_support \
  "${TRAIN_ROOT}/factorized/final_model"

touch "${RETENTION_ROOT}/FRONTIER_COMPLETE"
PYTHONPATH="${PYTHON_PACKAGES}:${ROOT}/repo" "${PYTHON}" "${EVAL_ANALYZER}" \
  --run-root "${RETENTION_ROOT}" \
  --solutions "${RETENTION_SOLUTIONS}" \
  --require-prediction-only
touch "${RUN_ROOT}/HOLDOUT30_DEFERRED_TO_GROUPWISE_INDEPENDENT_HORIZONS"
touch "${RUN_ROOT}/LONG_CONTINUE_COMPLETE"
echo "Long matched continuation and zero-support retention evaluation complete; holdout30 is deferred to the independently tuned groupwise runner at $(date --iso-8601=seconds)"
