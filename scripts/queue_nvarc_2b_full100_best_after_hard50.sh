#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/media/jcole75/8T/1aaa-2026-arc-data}"
ARC2026="${ARC2026:-/home/jcole75/arc2026}"
SOURCE_EXP="${SOURCE_EXP:-${ROOT}/work/experiments/nvarc_2b_arc15_hard50_faithful_20260519}"
FULL_EXP="${FULL_EXP:-${ROOT}/work/experiments/nvarc_2b_arc15_hard100_best_faithful_$(date +%Y%m%d_%H%M%S)}"
KEY_FILE="${KEY_FILE:-${ROOT}/eval_sets/arc15_hard100/hard100_keys.txt}"
CHALLENGES="${CHALLENGES:-${ROOT}/eval_sets/arc15_hard100/arc-agi-1-5_eval_set_100_hard_challenges.json}"
SOLUTIONS="${SOLUTIONS:-${ROOT}/eval_sets/arc15_hard100/arc-agi-1-5_eval_set_100_hard_solutions.json}"
BASE_MODEL="${BASE_MODEL:-/media/jcole75/Acer/arc2026-models/nvarc/qwen3_2b_grids15_sft141}"
MAX_SECONDS_PER_KEY="${MAX_SECONDS_PER_KEY:-1800}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
LOG_DIR="${LOG_DIR:-${ROOT}/work/experiments/logs}"
mkdir -p "${LOG_DIR}" "$(dirname "${KEY_FILE}")"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/nvarc_2b_full100_best_queue.log}"

log() {
  echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG_PATH}"
}

if [[ -n "${WAIT_FOR_PID:-}" ]]; then
  log "waiting for pid ${WAIT_FOR_PID} before selecting best 2B condition"
  while kill -0 "${WAIT_FOR_PID}" 2>/dev/null; do
    sleep "${WAIT_POLL_SECONDS:-120}"
  done
fi

if [[ ! -s "${KEY_FILE}" ]]; then
  for idx in $(seq 1 100); do
    printf 'task_%s\n' "${idx}"
  done > "${KEY_FILE}"
fi

if [[ ! -d "${SOURCE_EXP}/eval" ]]; then
  log "missing source eval dir: ${SOURCE_EXP}/eval"
  exit 1
fi

best_line="$(
  for log_file in "${SOURCE_EXP}"/eval/*/eval.log; do
    [[ -s "${log_file}" ]] || continue
    condition="$(basename "$(dirname "${log_file}")")"
    score="$(awk '/\\*\\*\\* Reload score:/ {print $4}' "${log_file}" | tail -1)"
    [[ -n "${score}" ]] || continue
    printf '%s\t%s\n' "${score}" "${condition}"
  done | sort -rn | head -1
)"

if [[ -z "${best_line}" ]]; then
  log "no completed 2B hard50 conditions with reload scores found"
  exit 1
fi

best_score="$(cut -f1 <<<"${best_line}")"
condition="$(cut -f2 <<<"${best_line}")"
case "${condition}" in
  base_sorokin_2b)
    model_path="${BASE_MODEL}"
    ;;
  step*)
    step="${condition#step}"
    model_path="${ROOT}/work/hf_exports/qwen3_2b_nemo_rebuilt_step${step}_hf"
    ;;
  *)
    log "do not know how to map condition '${condition}' to a model path"
    exit 1
    ;;
esac

if [[ ! -d "${model_path}" ]]; then
  log "selected model path does not exist: ${model_path}"
  exit 1
fi

keys="$(paste -sd, "${KEY_FILE}")"
log "selected best hard50 condition=${condition}, score=${best_score}, model=${model_path}"
log "starting full100 eval in ${FULL_EXP}"

cd "${ROOT}"
EXP="${FULL_EXP}" \
COMPETITION_DIR="${ROOT}/eval_sets/arc15_hard100" \
TEST_CHALLENGES_PATH="${CHALLENGES}" \
EVALUATION_CHALLENGES_PATH="${CHALLENGES}" \
EVALUATION_SOLUTIONS_PATH="${SOLUTIONS}" \
MAX_SECONDS_PER_KEY="${MAX_SECONDS_PER_KEY}" \
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH}" \
  scripts/eval_nvarc_2b_full_model_faithful_keys.sh "${model_path}" "${keys}" "${condition}_hard100"

log "full100 eval complete; summarizing"
"${ARC2026}/.venv/bin/python" "${ROOT}/scripts/summarize_nvarc_rebuild_compare.py" \
  --root "${FULL_EXP}" \
  --eval-subdir eval \
  --summary-prefix summary \
  --conditions "${condition}_hard100" \
  | tee -a "${LOG_PATH}"

log "done: ${FULL_EXP}"
