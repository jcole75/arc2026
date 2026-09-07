#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 1 ]]; then echo "usage: $0 VERIFIED_LORA_SELECTION" >&2; exit 2; fi
REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
RUN_ROOT=${BASE}/factorized_id_stop_at_selected_lora_v128_db64_r16
SELECTION=$1
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_id_stop_selected_horizon.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}
read -r STEPS LORA_LR PROMPT_LR < <("${PYTHON}" -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="verified" and x["endpoint_bracketed"] is True; print(int(x["selected_steps"]),float(x["selected_lora_learning_rate"]),float(x["selected_prompt_learning_rate"]))' "${SELECTION}")
CANDIDATES=(); for value in 8 32 64 128 256; do (( value <= STEPS )) && CANDIDATES+=("${value}"); done
mkdir -p "${RUN_ROOT}"

export RUN_ROOT SELECTION CHALLENGES MODEL EVALUATOR AUDITOR ANALYZER VERIFIER TASKS STEPS LORA_LR PROMPT_LR
export CANDIDATE_CSV=$(IFS=,; echo "${CANDIDATES[*]}")
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
 return h.hexdigest()
root=Path(os.environ["RUN_ROOT"])
receipt={"schema":"nvarc-qwen2b-factorized-id-stop-selected-horizon-v1","status":"preregistered_prediction_only","created_utc":datetime.now(timezone.utc).isoformat(),"lora_selection_path":str(Path(os.environ["SELECTION"]).resolve()),"lora_selection_sha256":digest(os.environ["SELECTION"]),"prompt_step_candidates":[int(x) for x in os.environ["CANDIDATE_CSV"].split(",")],"fixed":{"steps":int(os.environ["STEPS"]),"mode":"factorized","lora_learning_rate":float(os.environ["LORA_LR"]),"prompt_learning_rate":float(os.environ["PROMPT_LR"]),"task_group_size":30,"train_views":4,"decode_views":128,"decode_batch_size":64,"virtual_tokens":4,"lora_r":16,"lora_alpha":16,"seed":42},"challenge_sha256":digest(os.environ["CHALLENGES"]),"model_config_sha256":digest(Path(os.environ["MODEL"])/"config.json"),"evaluator_sha256":digest(os.environ["EVALUATOR"]),"auditor_sha256":digest(os.environ["AUDITOR"]),"analyzer_sha256":digest(os.environ["ANALYZER"]),"verifier_sha256":digest(os.environ["VERIFIER"]),"solutions_not_opened_or_hashed":True}
path=root/"frontier_config.json"
if path.exists():
 old=json.loads(path.read_text()); [x.pop("created_utc",None) for x in (old,receipt)]; assert old==receipt,"existing preregistration drift"
else:
 tmp=path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n"); tmp.replace(path)
PY

for prompt_steps in "${CANDIDATES[@]}"; do
  label=factorized_lora_selected_plr_selected_ps${prompt_steps}_s${STEPS}; output=${RUN_ROOT}/${label}
  if [[ ! -f "${output}/COMPLETE" || -f "${output}/FAILED" ]]; then
    env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
      "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" \
      --task-ids "${TASKS}" --task-group-size 30 --views 128 --train-views 4 --virtual-tokens 4 \
      --steps "${STEPS}" --prompt-learning-rate "${PROMPT_LR}" --lora-learning-rate "${LORA_LR}" \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 32 \
      --mode factorized --prompt-steps "${prompt_steps}"
    "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
  fi
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/final_selection.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
