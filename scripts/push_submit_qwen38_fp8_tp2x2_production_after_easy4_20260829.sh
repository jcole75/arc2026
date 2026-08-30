#!/usr/bin/env bash
set -Eeuo pipefail

# Only one watcher may cross the push/submit boundary.  The receipt check below
# is idempotent, but without a process lock two waiters could both observe an
# absent receipt after the gate completes.
exec 9>/run/user/$(id -u)/arc-qwen38-fp8-tp2x2-production-submit-20260829.lock
if ! flock -n 9; then
  printf '[%s] another production submission watcher holds the lock; exiting\n' "$(date -Is)"
  exit 0
fi

repo=/home/jcole75/arc2026
gate_kernel=jcole75/qwen38-fp8-tp2x2-c4-easy4-b8k-code30k-20260829
gate_archive=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-c4-easy4-b8k-code30k-kaggle-20260829
kernel_id=jcole75/opencode-qwen38-fp8-tp2x2-c6-medium-prod-20260829
kernel_title='OpenCode Qwen38 FP8 TP2x2 C6 Medium Prod 20260829'
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c6-fp8kv-production-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_submission_notebook.py
expected_generator_sha=3bdb6ec6133dc7a15b1f7410c234474fbf5bdce861cf37f757b8adbb0b67c6d9
competition=arc-prize-2026-arc-agi-2
description='Q38_FP8_TP2X2_C6_MEDIUM_TOOLFIRST_12K_PROD_20260829'
receipt_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-65k-c6-fp8kv-codeonly-production-submission-20260829
receipt=$receipt_root/submission_receipt.json
remote_marker=/home/ubuntu/arc2026/eval_out/kaggle_fp8_production_submission_20260829.json
selected_output_limit=12288
selected_precommit_output_limit=1

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
mkdir -p "$receipt_root"

generate_selected_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
  PYTHONPATH=scripts .venv/bin/python "$generator" \
    --topology tp2x2 \
    --output "$source_path" \
    --output-limit "$selected_output_limit" \
    --precommit-output-limit "$selected_precommit_output_limit" >/dev/null
  expected_source_sha=$(sha256sum "$source_path" | awk '{print $1}')
}

verify_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
  PYTHONPATH=scripts .venv/bin/python "$generator" \
    --topology tp2x2 \
    --output "$source_path" \
    --output-limit "$selected_output_limit" \
    --precommit-output-limit "$selected_precommit_output_limit" >/dev/null
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

publish_existing_receipt() {
  [[ -s "$receipt" ]]
  scp -q "$receipt" ubuntu@192.222.50.245:"$remote_marker"
  say "published existing Kaggle submission receipt to GH200A"
}

if [[ -s "$receipt" ]]; then
  publish_existing_receipt
  exit 0
fi

say "verifying the archived final Kaggle test and its explicit invalid-gate record"
status=$(.venv/bin/kaggle kernels status "$gate_kernel" 2>/dev/null || true)
[[ "$status" == *COMPLETE* ]]
[[ -s "$gate_archive/independent_score.json" ]]
[[ -s "$gate_archive/INVALID_GATE.json" ]]
[[ -s "$gate_archive/FAILED" ]]
[[ -s "$gate_archive/SHA256SUMS" ]]
(cd "$gate_archive" && sha256sum -c SHA256SUMS >/dev/null)
.venv/bin/python - "$gate_archive/independent_score.json" "$gate_archive/INVALID_GATE.json" <<'PY'
import json, sys

score = json.load(open(sys.argv[1]))
gate = json.load(open(sys.argv[2]))
expected = {
    "task_count": 3,
    "query_count": 3,
    "protocol_clean_tasks": 3,
    "successful_forbidden_executions": 0,
    "error_queries": 3,
}
for key, value in expected.items():
    if score.get(key) != value:
        raise SystemExit(f"final-test evidence drifted at {key}: {score.get(key)} != {value}")
assert gate["classification"] == "infrastructure_valid_production_gate_invalid"
assert gate["planned_task_count"] == 4
assert gate["checkpointed_task_count"] == 3
assert gate["production_response"] == "medium_tool_first_12k"
print("final Kaggle test is immutably archived as gate-invalid; proceeding with the preregistered production response")
PY

# The last permitted Kaggle experiment showed that xhigh used the full L4
# generation window before its first solver edit.  Production therefore uses
# the already-supported medium tool-first path, a 12K response cap, a 30-minute
# stage bound, and no independent precommit request.  The two TP=2 replicas,
# FP8 KV cache, hardened offline sandbox, and runtime provenance are unchanged.
generate_selected_source
say "generated selected output/precommit envelope $selected_output_limit/$selected_precommit_output_limit source_sha=$expected_source_sha"

verify_source

submissions_csv=$receipt_root/submissions_before.csv
.venv/bin/kaggle competitions submissions -c "$competition" --csv >"$submissions_csv"
existing_ref=$(
  .venv/bin/python - "$submissions_csv" "$description" <<'PY'
import csv, sys
rows = [row for row in csv.DictReader(open(sys.argv[1], newline="")) if row.get("description") == sys.argv[2]]
print(rows[0]["ref"] if rows else "")
PY
)
if [[ -n "$existing_ref" ]]; then
  .venv/bin/python - "$submissions_csv" "$description" "$kernel_id" "$receipt" "$expected_source_sha" <<'PY'
import csv, json, pathlib, sys
csv_path, description, kernel, output, source_sha = sys.argv[1:]
row = next(row for row in csv.DictReader(open(csv_path, newline="")) if row.get("description") == description)
payload = {
    "competition": "arc-prize-2026-arc-agi-2",
    "kernel": kernel,
    "version": 1,
    "submission_ref": int(row["ref"]),
    "description": description,
    "status_at_receipt": row.get("status"),
    "date": row.get("date"),
    "source_sha256": source_sha,
    "public_kernel_status_at_receipt": "KernelWorkerStatus.CANCEL_ACKNOWLEDGED",
    "recovered_after_canceled_public_run": True,
}
pathlib.Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
  publish_existing_receipt
  exit 0
fi

if .venv/bin/kaggle kernels status "$kernel_id" >/dev/null 2>&1; then
  say "production kernel already exists without a matching submission receipt; refusing version 2" >&2
  exit 1
fi

quota_json=$(
  PYTHONPATH=scripts .venv/bin/python - <<'PY'
import json
from push_kaggle_kernel import _fetch_gpu_quota_snapshot
print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))
PY
)
QUOTA_JSON="$quota_json" .venv/bin/python - <<'PY'
import json, os
remaining = float(json.loads(os.environ["QUOTA_JSON"])["remaining_unreserved_gpu_hours"])
if remaining < 10.0:
    raise SystemExit(f"only {remaining:.3f} unreserved Kaggle GPU hours remain")
PY
say "pushing exact private/offline TP2x2 production notebook"
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title "$kernel_title" \
  --dataset-source jcole75/arc2026-qwen38-opencode-runtime \
  --dataset-source jcole75/qwen38-vllm026-cu13-runtime-py312 \
  --model-source mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1 \
  --no-default-datasets \
  --no-default-models \
  --machine-shape NvidiaL4 \
  --accelerator NvidiaL4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 \
  --docker-image-pinning-type original \
  --offline \
  --timeout 43200 \
  --min-remaining-gpu-hours 10

verify_source
remote_dir=$(mktemp -d)
.venv/bin/kaggle kernels pull "$kernel_id" -p "$remote_dir" --metadata
remote_source=$(find "$remote_dir" -maxdepth 1 -type f -name '*.ipynb' -print -quit)
[[ -n "$remote_source" ]]
.venv/bin/python - "$source_path" "$remote_source" "$remote_dir/kernel-metadata.json" "$kernel_id" <<'PY'
import json, sys

local_path, remote_path, metadata_path, kernel_id = sys.argv[1:]
local = json.load(open(local_path))
remote = json.load(open(remote_path))

def source(cell):
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value

assert local["metadata"] == remote["metadata"]
assert len(local["cells"]) == len(remote["cells"])
for index, (left, right) in enumerate(zip(local["cells"], remote["cells"], strict=True)):
    assert left.get("cell_type") == right.get("cell_type"), index
    assert left.get("metadata") == right.get("metadata"), index
    assert source(left) == source(right), index
metadata = json.load(open(metadata_path))
assert metadata["id"] == kernel_id
assert metadata["is_private"] is True
assert metadata["enable_internet"] is False
assert metadata["machine_shape"] == "NvidiaL4"
assert metadata["kernel_sources"] == []
assert metadata["dataset_sources"] == [
    "jcole75/arc2026-qwen38-opencode-runtime",
    "jcole75/qwen38-vllm026-cu13-runtime-py312",
]
PY

say "submitting exact production kernel version 1 once"
.venv/bin/kaggle competitions submit "$competition" \
  -f submission.json \
  -k "$kernel_id" \
  -v 1 \
  -m "$description" | tee "$receipt_root/submit.stdout"

for _ in $(seq 1 30); do
  .venv/bin/kaggle competitions submissions -c "$competition" --csv >"$receipt_root/submissions_after.csv"
  if .venv/bin/python - "$receipt_root/submissions_after.csv" "$description" "$kernel_id" "$receipt" "$expected_source_sha" <<'PY'
import csv, json, pathlib, sys
csv_path, description, kernel, output, source_sha = sys.argv[1:]
rows = [row for row in csv.DictReader(open(csv_path, newline="")) if row.get("description") == description]
if len(rows) != 1:
    raise SystemExit(1)
row = rows[0]
payload = {
    "competition": "arc-prize-2026-arc-agi-2",
    "kernel": kernel,
    "version": 1,
    "submission_ref": int(row["ref"]),
    "description": description,
    "status_at_receipt": row.get("status"),
    "date": row.get("date"),
    "source_sha256": source_sha,
}
pathlib.Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
  then
    break
  fi
  sleep 10
done
[[ -s "$receipt" ]]
sha256sum "$source_path" "$gate_archive/independent_score.json" "$receipt" >"$receipt_root/SHA256SUMS"
(cd "$receipt_root" && sha256sum -c SHA256SUMS >/dev/null)
publish_existing_receipt
say "production submission accepted exactly once and OPSD gate released"
