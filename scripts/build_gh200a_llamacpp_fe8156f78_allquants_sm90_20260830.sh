#!/usr/bin/env bash
set -Eeuo pipefail

source_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants
build_dir=$source_dir/build-allquants-sm90
commit=fe8156f789011f6ea0baf6917ea09f88b89d9554
receipt=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/BUILD_RECEIPT.json

if [[ -s "$receipt" ]]; then
  test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"
  grep -qx 'GGML_CUDA_FA_ALL_QUANTS:BOOL=ON' "$build_dir/CMakeCache.txt"
  "$build_dir/bin/llama-server" --version
  exit 0
fi

if [[ ! -e "$source_dir" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$source_dir"
  git -C "$source_dir" fetch --depth=1 origin "$commit"
  git -C "$source_dir" checkout --detach "$commit"
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"

cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 \
  -DGGML_CCACHE=ON \
  -DGGML_RPC=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_CURL=OFF
cmake --build "$build_dir" --target llama-server --parallel 4

test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"
grep -qx 'GGML_CUDA_FA_ALL_QUANTS:BOOL=ON' "$build_dir/CMakeCache.txt"
"$build_dir/bin/llama-server" --version

python3 - "$source_dir" "$build_dir" "$commit" "$receipt" <<'PY'
import hashlib
import json
import pathlib
import subprocess
import sys
import time

source = pathlib.Path(sys.argv[1])
build = pathlib.Path(sys.argv[2])
commit = sys.argv[3]
receipt = pathlib.Path(sys.argv[4])
paths = [
    build / "bin" / "llama-server",
    build / "bin" / "libggml-cuda.so.0.20.2",
    build / "bin" / "libllama-server-impl.so",
    build / "bin" / "libllama.so.0.1.2",
    build / "bin" / "libggml-base.so.0.20.2",
    build / "bin" / "libggml-cpu.so.0.20.2",
]


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


payload = {
    "protocol": "llamacpp-fe8156f78-allquants-sm90-build-v1",
    "created_unix": time.time(),
    "source_commit": commit,
    "source_origin": subprocess.check_output(
        ["git", "-C", str(source), "remote", "get-url", "origin"], text=True
    ).strip(),
    "cuda_architectures": "90",
    "ggml_cuda_fa_all_quants": True,
    "artifacts": {
        str(path): {"bytes": path.stat().st_size, "sha256": sha(path)}
        for path in paths
    },
}
receipt.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
