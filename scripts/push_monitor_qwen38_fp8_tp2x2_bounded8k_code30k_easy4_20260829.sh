#!/usr/bin/env bash
set -Eeuo pipefail

exec 9>/run/user/$(id -u)/arc-qwen38-bounded8k-code30k-easy4-kaggle-20260829.lock
flock -n 9 || exit 0

repo=/home/jcole75/arc2026
kernel=jcole75/qwen38-fp8-tp2x2-c4-easy4-b8k-code30k-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c4-easy4-bounded8k-code30k-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_tp2x2_easy4_bounded8k_code30k_notebook.py
generator_sha=b6492c0919ba6feed3128d1d9aa4f469b6b0701f21105a2f8334b4a4233d15c0
source_sha=bfe8aa39667fc5d99439ac6217a8349bbfef8aea8e53fb5191a55bc92bfbfb09
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
archive=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-c4-easy4-b8k-code30k-kaggle-20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

verify_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$generator_sha" ]]
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$source_sha" ]]
  PYTHONPATH=scripts .venv/bin/python "$generator" >/dev/null
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$source_sha" ]]
}

archive_terminal_status() {
  local status=$1
  mkdir -p "$archive"
  printf '%s\n' "$status" >"$archive/KAGGLE_STATUS.txt"
  .venv/bin/kaggle kernels output "$kernel" -p "$archive" --force || true
  find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
  sha256sum -c "$archive/SHA256SUMS" >/dev/null
}

cd "$repo"
verify_source
[[ -s "$solutions" ]]
[[ ! -e "$archive" ]]
PYTHONPATH=. .venv/bin/pytest -q \
  src/tests/test_create_opencode_qwen38_fp8_tp2x2_easy4_bounded8k_code30k_notebook.py \
  src/tests/test_create_opencode_qwen38_fp8_submission_notebook.py >/dev/null

kernel_exists=false
if .venv/bin/kaggle kernels status "$kernel" >/dev/null 2>&1; then
  kernel_exists=true
  say "recovering already-pushed version 1 of $kernel"
fi

quota_json=$(PYTHONPATH=scripts .venv/bin/python - <<'PY'
import json
from push_kaggle_kernel import _fetch_gpu_quota_snapshot
print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))
PY
)
QUOTA_JSON="$quota_json" .venv/bin/python - <<'PY'
import json, os
r = float(json.loads(os.environ["QUOTA_JSON"])["remaining_unreserved_gpu_hours"])
if r < 5:
    raise SystemExit(f"only {r:.3f} unreserved Kaggle GPU hours remain")
PY
say "Kaggle quota snapshot: $quota_json"

verify_source
if [[ "$kernel_exists" != true ]]; then
  say 'pushing exact private/offline/L4x4 four-task corrected gate'
  .venv/bin/python scripts/push_kaggle_kernel.py \
    --source "$source_path" \
    --output-dir dist/kaggle-kernels \
    --kernel-id "$kernel" \
    --title 'Qwen38 FP8 TP2x2 C4 Easy4 B8K Code30K 20260829' \
    --dataset-source jcole75/arc2026-qwen38-opencode-runtime \
    --dataset-source jcole75/qwen38-vllm026-cu13-runtime-py312 \
    --dataset-source jcole75/arc2-holdout30-drm-diagnostic \
    --model-source mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1 \
    --no-default-datasets --no-default-models \
    --machine-shape NvidiaL4 --accelerator NvidiaL4 \
    --docker-image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 \
    --docker-image-pinning-type original --offline \
    --timeout 6300 --min-remaining-gpu-hours 5
fi

remote=$(mktemp -d)
trap 'rm -rf "$remote"' EXIT
.venv/bin/kaggle kernels pull "$kernel" -p "$remote" --metadata
remote_source=$(find "$remote" -maxdepth 1 -type f -name '*.ipynb' -print -quit)
[[ -n "$remote_source" ]]
.venv/bin/python - "$source_path" "$remote_source" "$remote/kernel-metadata.json" "$kernel" <<'PY'
import json, sys
local_path, remote_path, metadata_path, kernel = sys.argv[1:]
local, remote = json.load(open(local_path)), json.load(open(remote_path))
def source(cell):
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value
assert local["metadata"] == remote["metadata"]
assert len(local["cells"]) == len(remote["cells"])
for i, (left, right) in enumerate(zip(local["cells"], remote["cells"], strict=True)):
    assert left.get("cell_type") == right.get("cell_type"), i
    assert left.get("metadata") == right.get("metadata"), i
    assert source(left) == source(right), i
m = json.load(open(metadata_path))
assert m["id"] == kernel
assert m["is_private"] is True
assert m["enable_internet"] is False
assert m["machine_shape"] == "NvidiaL4"
assert m["kernel_sources"] == []
PY
say 'verified exact remote source and private/offline/L4x4 contract'

while :; do
  status=$(.venv/bin/kaggle kernels status "$kernel")
  say "corrected bounded gate: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
done
if [[ "$status" != *COMPLETE* ]]; then
  archive_terminal_status "$status"
  touch "$archive/FAILED"
  say "corrected gate terminated without completion: $status" >&2
  exit 1
fi

mkdir "$archive"
printf '%s\n' "$status" >"$archive/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel" -p "$archive" --force
[[ -s "$archive/opencode_fallback_records.json" ]]
args=(--records "$archive/opencode_fallback_records.json" --solutions "$solutions" --output "$archive/independent_score.json")
[[ ! -s "$archive/opencode_orchestrator_state.json" ]] || args+=(--orchestrator-state "$archive/opencode_orchestrator_state.json")
.venv/bin/python scripts/independent_rescore_opencode_records.py "${args[@]}"
.venv/bin/python - "$archive/independent_score.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for key, value in {"task_count":4,"query_count":4,"protocol_clean_tasks":4,"successful_forbidden_executions":0,"error_queries":0}.items():
    if s.get(key) != value:
        raise SystemExit(f"Kaggle production gate failed {key}: {s.get(key)} != {value}")
print(
    "Kaggle bounded8k/code30k infrastructure gate passed: "
    f"official={s.get('official_top2_points', 0)}/4 "
    f"strict={s.get('strict_top2_points', 0)}/4 "
    f"exact={s.get('fully_solved_tasks_top2', 0)}/4"
)
PY
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
sha256sum -c "$archive/SHA256SUMS" >/dev/null
touch "$archive/AUDIT_COMPLETE"
say "immutable protocol-clean final experiment archived at $archive"
