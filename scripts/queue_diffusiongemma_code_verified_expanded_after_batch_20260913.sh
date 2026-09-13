#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
benchmark=$base/opencode_diffusiongemma_code_batch_benchmark_20260913
root=$base/opencode_diffusiongemma_code_verified_expanded_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-verified-expanded-4ep-20260913

test -f "$root/PLAN.json"
test ! -e "$root/train_run/STARTED"
printf '%s\n' "$(date -Is) queued after code-generation batch benchmark" > "$root/QUEUED"
for ((attempt=0; attempt<1800; attempt++)); do
  [[ -f "$benchmark/QUEUE_TERMINAL" || -f "$benchmark/QUEUE_BLOCKED" ]] && break
  sleep 10
done
if [[ ! -f "$benchmark/QUEUE_TERMINAL" ]]; then
  printf '%s\n' "$(date -Is) batch benchmark did not complete cleanly" > "$root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$root" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
data = root / 'data'
plan = json.loads((root / 'PLAN.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert plan['schema'] == 'diffusiongemma-code-verified-expanded-4ep-plan-v1'
assert plan['run_id'] == root.name and plan['epochs'] == 4
assert all(sha(data / name) == digest for name, digest in plan['data_sha256'].items())
source = json.loads((data / 'SOURCE_RECEIPT.json').read_text())
token = json.loads((data / 'TOKEN_AUDIT.json').read_text())
base_receipt = json.loads((data / 'BASE_VERIFIED_RECEIPT.json').read_text())
extra_receipt = json.loads((data / 'EXTRA_VERIFIED_RECEIPT.json').read_text())
ast_receipt = json.loads((data / 'AST_VERIFIED_FITTING_RECEIPT.json').read_text())
exact = json.loads((data / 'train.holdout_audit.json').read_text())
d4 = json.loads((data / 'train.d4_palette_holdout30_audit.json').read_text())
arc1 = json.loads((data / 'train.arc1_panel_overlap.json').read_text())
assert source['output_sha256'] == token['corpus_sha256'] == sha(data / 'train.jsonl')
assert source['raw_rows'] == plan['raw_verified_rows'] == token['counts']['rows'] == 958
assert token['counts']['both_fit'] == plan['token_fitting_rows'] == 847
assert token['token_rows_sha256'] == sha(data / 'TOKEN_ROWS.jsonl')
assert source['parts'][0]['sha256'] == base_receipt['output_sha256']
assert source['parts'][1]['sha256'] == extra_receipt['output_sha256']
assert source['parts'][2]['sha256'] == ast_receipt['output_sha256']
assert [part['rows'] for part in source['parts']] == [587, 145, 226]
assert ast_receipt['selected_rows'] == plan['ast_shortened_verified_fitting_rows'] == 226
assert exact['selected_code_rows'] == d4['code_rows'] == arc1['source_rows'] == 958
assert not exact['flagged_rows'] and not d4['flagged'] and not d4['grid_flagged']
assert not arc1['flagged'] and arc1['panel_tasks'] == 15
assert d4['rows_with_no_parsed_visible_pairs'] == d4['rows_with_no_parsed_grid_blocks'] == 0
assert all(row['messages'][0]['role'] == 'user' and row.get('target_code')
           for row in (json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines()))
assert plan['query_labels_on_gh200'] is False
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
printf '%s\n' "$(date -Is) verified expanded code SFT started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/train_run/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) verified expanded code SFT failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
python3 - "$root" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
plan = json.loads((root / 'PLAN.json').read_text())
config = json.loads((root / 'train_run/CONFIG.json').read_text())
epoch = json.loads((root / 'train_run/EPOCH_04.json').read_text())
assert config['data_sha256'] == plan['data_sha256']['train.jsonl']
assert config['accepted_rows'] == plan['token_fitting_rows'] == 847
assert epoch['epoch'] == 4 and epoch['steps_total'] == 4 * config['accepted_rows']
assert not epoch['stopped'] and (root / 'train_run/adapter-epoch-04/adapter_model.safetensors').is_file()
PY
printf '%s\n' "$(date -Is) verified expanded code SFT complete" > "$root/QUEUE_TERMINAL"
