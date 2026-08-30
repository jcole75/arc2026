#!/usr/bin/env bash
set -euo pipefail

# CPU/network-only staging. This script does not stop or start any model server.
readonly LLAMA_COMMIT="0b5be7e4a25862bc2777d0c47eae18788a8c963a"
readonly DRAFT_SHA256="1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd"
readonly SRC_ROOT="/home/ubuntu/llama.cpp-dflash2-${LLAMA_COMMIT:0:8}"
readonly BUILD_ROOT="${SRC_ROOT}/build-cuda-sm90"
readonly MODEL_ROOT="/home/ubuntu/models/qwen38-dflash2"
readonly DRAFT_FILE="${MODEL_ROOT}/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
readonly DRAFT_PART="${DRAFT_FILE}.part"
readonly DRAFT_URL="https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/resolve/51962825493a48b846b40126d35c799ac4093ad0/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"

mkdir -p "${MODEL_ROOT}"

if [[ ! -d "${SRC_ROOT}/.git" ]]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "${SRC_ROOT}"
fi
git -C "${SRC_ROOT}" fetch --depth 1 origin "${LLAMA_COMMIT}"
git -C "${SRC_ROOT}" checkout --detach "${LLAMA_COMMIT}"
test "$(git -C "${SRC_ROOT}" rev-parse HEAD)" = "${LLAMA_COMMIT}"

cmake -S "${SRC_ROOT}" -B "${BUILD_ROOT}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build "${BUILD_ROOT}" --parallel 8 --target llama-server llama-bench
"${BUILD_ROOT}/bin/llama-server" --help | grep -q 'draft-dflash'

if [[ ! -f "${DRAFT_FILE}" ]] || ! echo "${DRAFT_SHA256}  ${DRAFT_FILE}" | sha256sum -c -; then
  curl --fail --location --retry 5 --retry-delay 5 --continue-at - \
    --output "${DRAFT_PART}" "${DRAFT_URL}"
  echo "${DRAFT_SHA256}  ${DRAFT_PART}" | sha256sum -c -
  mv "${DRAFT_PART}" "${DRAFT_FILE}"
fi

echo "${DRAFT_SHA256}  ${DRAFT_FILE}" | sha256sum -c -
printf 'READY llama_commit=%s draft_sha256=%s binary=%s draft=%s\n' \
  "${LLAMA_COMMIT}" "${DRAFT_SHA256}" \
  "${BUILD_ROOT}/bin/llama-server" "${DRAFT_FILE}"
