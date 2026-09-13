#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
benchmark=$base/opencode_diffusiongemma_code_batch_benchmark_20260913
root=$base/opencode_diffusiongemma_code_verified_allwidths_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-verified-allwidths-4ep-20260913

test -f "$root/PLAN.json"
test ! -e "$root/train_run/STARTED"
printf '%s\n' "$(date -Is) queued after code batch benchmark" > "$root/QUEUED"
for ((attempt=0; attempt<1800; attempt++)); do
  [[ -f "$benchmark/QUEUE_TERMINAL" || -f "$benchmark/QUEUE_BLOCKED" ]] && break
  sleep 10
done
if [[ ! -f "$benchmark/QUEUE_TERMINAL" && ! -f "$benchmark/QUEUE_BLOCKED" ]]; then
  printf '%s\n' "$(date -Is) predecessor batch benchmark did not terminate" > "$root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$root" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
data = root / 'data'
plan = json.loads((root / 'PLAN.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'train.jsonl': 'train_sha256',
    'train.py': 'trainer_sha256',
    'verified.receipt.json': 'verified_receipt_sha256',
    'normalization.receipt.json': 'normalization_receipt_sha256',
    'verification_audit.json': 'verification_audit_sha256',
    'CODE_TOKEN_AUDIT.json': 'token_audit_sha256',
    'train.holdout_audit.json': 'exact_holdout_audit_sha256',
    'train.d4_palette_holdout30_audit.json': 'd4_palette_holdout_audit_sha256',
}
assert plan['schema'] == 'diffusiongemma-code-verified-allwidths-4ep-plan-v1'
assert all(sha(data / filename) == plan[field] for filename, field in expected.items())
verified = json.loads((data / 'verified.receipt.json').read_text())
token = json.loads((data / 'CODE_TOKEN_AUDIT.json').read_text())
exact = json.loads((data / 'train.holdout_audit.json').read_text())
d4 = json.loads((data / 'train.d4_palette_holdout30_audit.json').read_text())
assert verified['selected_rows'] == plan['raw_verified_rows'] == token['selected'] == exact['selected_code_rows'] == d4['code_rows']
assert token['accepted'] == plan['token_fitting_rows'] >= 32
assert verified['output_sha256'] == plan['train_sha256']
assert not exact['flagged_rows'] and not d4['flagged'] and not d4['grid_flagged']
assert d4['rows_with_no_parsed_visible_pairs'] == d4['rows_with_no_parsed_grid_blocks'] == 0
assert all(row['messages'][0]['role'] == 'user' for row in (json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines()))
PY

if [[ -n "$(sudo docker ps --format '{{.Names}}')" ]]; then
  printf '%s\n' "$(date -Is) another container is running; refusing GPU dispatch" > "$root/QUEUE_BLOCKED"
  exit 1
fi
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$model:/model:ro" \
  -v "$root/data:/data:ro" \
  -v "$root/data/train.py:/work/train.py:ro" \
  -v "$root/train_run:/output" \
  arc/diffusiongemma-train:20260912 /work/train.py \
  > "$root/TRAIN_CONTAINER_ID"
printf '%s\n' "$(date -Is) verified all-width code SFT started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/train_run/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) verified code SFT failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
python3 - "$root" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
plan = json.loads((root / 'PLAN.json').read_text())
config = json.loads((root / 'train_run/CONFIG.json').read_text())
epoch = json.loads((root / 'train_run/EPOCH_04.json').read_text())
assert config['data_sha256'] == plan['train_sha256']
assert config['accepted_rows'] == plan['token_fitting_rows']
assert epoch['epoch'] == 4 and epoch['steps_total'] == 4 * config['accepted_rows']
assert not epoch['stopped'] and (root / 'train_run/adapter-epoch-04/adapter_model.safetensors').is_file()
PY
printf '%s\n' "$(date -Is) verified all-width code SFT complete" > "$root/QUEUE_TERMINAL"
