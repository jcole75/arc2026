#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 || $# > 5 )); then
  echo "usage: $0 CHALLENGES MODEL RUN_DIR {no-id|fresh-direct|fresh-projected} [PROJECTION]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${NVARC_PRIVATE_PYTHON:-${REPO_ROOT}/.venv/bin/python3}"
EVALUATOR="${SCRIPT_DIR}/nvarc_qwen_task_aug_embedding_lora_ttt.py"
VERIFIER="${SCRIPT_DIR}/verify_nvarc_qwen2b_private_prediction.py"
RUNNER="${SCRIPT_DIR}/run_nvarc_qwen2b_private_prediction.sh"
SHARED_CONTRACT_VERIFIER="${SCRIPT_DIR}/verify_nvarc_qwen2b_taskid_long_continue.py"
CHALLENGES="$(realpath "$1")"
MODEL="$(realpath "$2")"
RUN_DIR="$(realpath -m "$3")"
CONDITIONING_MODE=$4
PROJECTION=${5:-}
TRAIN_BATCH_SIZE=${NVARC_PRIVATE_TRAIN_BATCH_SIZE:-1}
LORA_LR=${NVARC_PRIVATE_LORA_LR:-5e-5}
PROMPT_LR=${NVARC_PRIVATE_PROMPT_LR:-1e-4}
PROMPT_STEPS=${NVARC_PRIVATE_PROMPT_STEPS:-64}
VIEWS=128
DECODE_BATCH_SIZE=${NVARC_PRIVATE_DECODE_BATCH_SIZE:-64}
MAX_NEW_TOKENS=920
SEED=42
SELECTION_VERIFICATION=${NVARC_PRIVATE_SELECTION_VERIFICATION:-}
SELECTION_RUNNER=${NVARC_PRIVATE_SELECTION_RUNNER:-}

if [[ -n "${SELECTION_VERIFICATION}" || -n "${SELECTION_RUNNER}" ]]; then
  if [[ -z "${SELECTION_VERIFICATION}" || -z "${SELECTION_RUNNER}" ]]; then
    echo "selected replay requires both selection verification and selection runner" >&2
    exit 2
  fi
  SELECTION_VERIFICATION="$(realpath "${SELECTION_VERIFICATION}")"
  SELECTION_RUNNER="$(realpath "${SELECTION_RUNNER}")"
fi

case "${CONDITIONING_MODE}" in
  no-id|fresh-direct)
    if [[ -n "${PROJECTION}" ]]; then
      echo "${CONDITIONING_MODE} does not accept a projection" >&2
      exit 2
    fi
    ;;
  fresh-projected)
    if [[ -z "${PROJECTION}" ]]; then
      echo "fresh-projected requires conditioning_projection.pt" >&2
      exit 2
    fi
    PROJECTION="$(realpath "${PROJECTION}")"
    ;;
  *)
    echo "unknown conditioning mode: ${CONDITIONING_MODE}" >&2
    exit 2
    ;;
esac

unset SOLUTIONS
mkdir -p "${RUN_DIR}"
rm -f "${RUN_DIR}/PRIVATE_PREDICTION_COMPLETE" "${RUN_DIR}/private_prediction_receipt.json"
export EVALUATOR VERIFIER RUNNER SHARED_CONTRACT_VERIFIER CHALLENGES MODEL RUN_DIR CONDITIONING_MODE PROJECTION
export TRAIN_BATCH_SIZE LORA_LR PROMPT_LR PROMPT_STEPS VIEWS DECODE_BATCH_SIZE MAX_NEW_TOKENS SEED
export SELECTION_VERIFICATION SELECTION_RUNNER
TASKS="$(${PYTHON} - <<'PY'
import json, os
from pathlib import Path

challenges=json.loads(Path(os.environ["CHALLENGES"]).read_text())
if not isinstance(challenges,dict) or not challenges:
    raise SystemExit("private challenges must be a nonempty object")
for task_id,task in challenges.items():
    for query in task.get("test") or []:
        if set(query)!={"input"}:
            raise SystemExit(f"private challenge contains test output: {task_id}")
print(",".join(sorted(challenges)))
PY
)"
export TASKS

"${PYTHON}" - <<'PY'
import hashlib,json,os
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def verify_model_manifest(model, manifest):
    records=json.loads(manifest.read_text())
    if not isinstance(records,list) or not records:
        raise SystemExit("private model manifest must be a nonempty list")
    listed=set()
    for record in records:
        if set(record)!={"path","bytes","sha256"}:
            raise SystemExit("private model manifest record schema drift")
        relative=Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in listed:
            raise SystemExit("private model manifest contains an unsafe or duplicate path")
        listed.add(str(relative))
        path=model/relative
        if not path.is_file() or path.stat().st_size!=int(record["bytes"]):
            raise SystemExit(f"private model artifact size/missing mismatch: {relative}")
        if digest(path)!=record["sha256"]:
            raise SystemExit(f"private model artifact hash mismatch: {relative}")
    actual={
        str(path.relative_to(model)) for path in model.rglob("*")
        if path.is_file() and path.name!="SHA256_MANIFEST.json"
    }
    if actual!=listed:
        raise SystemExit("private model manifest file coverage drift")

model=Path(os.environ["MODEL"])
manifest=model/"SHA256_MANIFEST.json"
if not manifest.is_file():
    raise SystemExit(f"private model lacks SHA256_MANIFEST.json: {model}")
verify_model_manifest(model,manifest)
projection=os.environ["PROJECTION"] or None
receipt={
    "schema":"nvarc_qwen2b_private_prediction_v1",
    "challenges":os.environ["CHALLENGES"],
    "challenges_sha256":digest(os.environ["CHALLENGES"]),
    "task_ids":os.environ["TASKS"].split(","),
    "model":str(model),
    "model_manifest_sha256":digest(manifest),
    "conditioning_mode":os.environ["CONDITIONING_MODE"],
    "conditioning_projection":projection,
    "conditioning_projection_sha256":digest(projection) if projection else None,
    "train_batch_size":int(os.environ["TRAIN_BATCH_SIZE"]),
    "lora_learning_rate":float(os.environ["LORA_LR"]),
    "prompt_learning_rate":float(os.environ["PROMPT_LR"]),
    "prompt_steps":int(os.environ["PROMPT_STEPS"]),
    "views":int(os.environ["VIEWS"]),
    "decode_batch_size":int(os.environ["DECODE_BATCH_SIZE"]),
    "max_new_tokens":int(os.environ["MAX_NEW_TOKENS"]),
    "seed":int(os.environ["SEED"]),
    "evaluator":os.environ["EVALUATOR"],
    "evaluator_sha256":digest(os.environ["EVALUATOR"]),
    "runner":os.environ["RUNNER"],
    "runner_sha256":digest(os.environ["RUNNER"]),
    "shared_contract_verifier":os.environ["SHARED_CONTRACT_VERIFIER"],
    "shared_contract_verifier_sha256":digest(os.environ["SHARED_CONTRACT_VERIFIER"]),
    "verifier_sha256":digest(os.environ["VERIFIER"]),
    "selection_verification":os.environ["SELECTION_VERIFICATION"] or None,
    "selection_verification_sha256":(
        digest(os.environ["SELECTION_VERIFICATION"])
        if os.environ["SELECTION_VERIFICATION"] else None
    ),
    "selection_runner":os.environ["SELECTION_RUNNER"] or None,
    "selection_runner_sha256":(
        digest(os.environ["SELECTION_RUNNER"])
        if os.environ["SELECTION_RUNNER"] else None
    ),
    "solutions_argument_supported_by_wrapper":False,
    "solutions_environment_variable_unset":True,
    "fresh_private_task_ids":True,
}
path=Path(os.environ["RUN_DIR"])/"private_run_config.json"
temporary=path.with_name(path.name+".tmp")
temporary.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
temporary.replace(path)
PY

extra_args=()
case "${CONDITIONING_MODE}" in
  no-id) extra_args+=(--disable-prompt) ;;
  fresh-direct) ;;
  fresh-projected) extra_args+=(--conditioning-checkpoint "${PROJECTION}") ;;
esac

env -u SOLUTIONS \
  "${PYTHON}" "${EVALUATOR}" \
    --model "${MODEL}" \
    --challenges "${CHALLENGES}" \
    --run-dir "${RUN_DIR}/prediction" \
    --task-ids "${TASKS}" \
    --mode factorized \
    --injection additive \
    --views "${VIEWS}" \
    --virtual-tokens 1 \
    --steps 64 \
    --train-examples 64 \
    --train-batch-size "${TRAIN_BATCH_SIZE}" \
    --decode-batch-size "${DECODE_BATCH_SIZE}" \
    --write-adaptation-cache "${RUN_DIR}/adaptation_cache" \
    --prompt-learning-rate "${PROMPT_LR}" \
    --prompt-steps "${PROMPT_STEPS}" \
    --lora-learning-rate "${LORA_LR}" \
    --lora-r 16 \
    --lora-alpha 16 \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --seed "${SEED}" \
    --log-every 16 \
    "${extra_args[@]}"

env -u SOLUTIONS "${PYTHON}" "${VERIFIER}" --root "${RUN_DIR}"
