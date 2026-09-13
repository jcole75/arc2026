#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
train=$base/opencode_diffusiongemma_code_shortfull_4ep_20260913
eval_root=$base/opencode_diffusiongemma_code_shortfull_eval_holdout15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
train_container=arc-diffusiongemma-code-shortfull-4ep-20260913
eval_container=arc-diffusiongemma-code-shortfull-eval15-20260913

test -f "$train/PLAN.json"
test -f "$eval_root/PLAN.json"
test -f "$eval_root/data/challenges.json"
test -f "$eval_root/data/PANEL.json"
test -f "$eval_root/generator.py"
test ! -e "$eval_root/generation/STARTED"
printf '%s\n' "$(date -Is) queued behind $train_container" > "$eval_root/QUEUED"

train_exit=$(sudo docker wait "$train_container")
if [[ "$train_exit" != 0 ]] || [[ ! -f "$train/train_run/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) training did not complete cleanly; exit=$train_exit" > "$eval_root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$train/train_run" "$eval_root" <<'PY'
import hashlib, json, pathlib, sys
train = pathlib.Path(sys.argv[1])
root = pathlib.Path(sys.argv[2])
config = json.loads((train / 'CONFIG.json').read_text())
epoch = json.loads((train / 'EPOCH_04.json').read_text())
plan = json.loads((root / 'PLAN.json').read_text())
panel = json.loads((root / 'data/PANEL.json').read_text())
challenges = json.loads((root / 'data/challenges.json').read_text())
assert config['epochs'] == 4 and epoch['epoch'] == 4
assert epoch['steps_total'] == config['accepted_rows'] * 4
assert not epoch['stopped'] and (train / 'adapter-epoch-04/adapter_model.safetensors').is_file()
assert plan['panel_ids'] == panel['task_ids'] and set(plan['panel_ids']) == set(challenges)
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(root / 'data/challenges.json') == plan['challenge_sha256']
assert digest(root / 'generator.py') == plan['generator_sha256']
assert all(all(set(item) == {'input'} for item in task['test']) for task in challenges.values())
PY

sudo docker run -d \
  --name "$eval_container" \
  --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$train/train_run/adapter-epoch-04:/adapter:ro" \
  -v "$eval_root/generator.py:/work/eval.py:ro" \
  -v "$eval_root/data:/data:ro" \
  -v "$eval_root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/eval.py \
  > "$eval_root/EVAL_CONTAINER_ID"
printf '%s\n' "$(date -Is) evaluation container started" > "$eval_root/DISPATCHED"

eval_exit=$(sudo docker wait "$eval_container")
if [[ "$eval_exit" != 0 ]] || [[ ! -f "$eval_root/generation/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) evaluation failed; exit=$eval_exit" > "$eval_root/QUEUE_BLOCKED"
  exit 1
fi
printf '%s\n' "$(date -Is) training and raw generation completed; host scoring pending" > "$eval_root/QUEUE_TERMINAL"
