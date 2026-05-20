#!/usr/bin/env bash

set -euo pipefail

mode="${1:-run}"
python_bin="${2:-python3}"
shift 2 || true

declare -A preserved=()

preserve_exact() {
    local name=""
    for name in "$@"; do
        if [[ -v "$name" ]]; then
            preserved["$name"]="${!name}"
        fi
    done
}

preserve_prefixed_env() {
    local prefix="$1"
    local name=""
    local value=""
    while IFS='=' read -r name value; do
        if [[ "$name" == "$prefix"* ]]; then
            preserved["$name"]="$value"
        fi
    done < <(env)
}

restore_preserved() {
    local name=""
    for name in "${!preserved[@]}"; do
        export "$name=${preserved[$name]}"
    done
}

preserve_exact \
    MODEL_CONFIG_MODULES \
    MODEL_PATHS \
    GIOTTO_LONGT5_MODEL_PATH \
    GIOTTO_MODEL_PATH \
    GIOTTI_LONGT5_MODEL_PATH \
    GIOTTI_MODEL_PATH \
    ARC_DATA_PATH \
    DATA_PATH \
    PRESERVE_FINETUNED_MODEL \
    TEST_MODE_TASK_IDS \
    TEST_MODE_NUM_TASKS \
    TEST_MODE_TTT_ITEMS \
    TEST_MODE_INFERENCE_ITEMS
preserve_prefixed_env "NVARC_"
preserve_prefixed_env "ARCHITECTS_"
preserve_prefixed_env "T5GEMMA2_"

set -a
if [[ -f .env ]]; then
    # shellcheck disable=SC1091
    source .env
fi
set +a

restore_preserved

if [[ -z "${GIOTTO_LONGT5_MODEL_PATH:-}" && -n "${GIOTTI_LONGT5_MODEL_PATH:-}" ]]; then
    export GIOTTO_LONGT5_MODEL_PATH="${GIOTTI_LONGT5_MODEL_PATH}"
fi
if [[ -z "${GIOTTO_MODEL_PATH:-}" && -n "${GIOTTI_MODEL_PATH:-}" ]]; then
    export GIOTTO_MODEL_PATH="${GIOTTI_MODEL_PATH}"
fi

if [[ "$mode" == "test" ]]; then
    export TEST_MODE=true
fi

if [[ "$#" -gt 0 ]]; then
    exec "$python_bin" "$@"
fi

exec "$python_bin" -m src.main
