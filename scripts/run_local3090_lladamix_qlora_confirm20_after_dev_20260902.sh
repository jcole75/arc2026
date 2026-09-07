#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
dev_unit=arc-local3090-lladamix-qlora-curve200-arc15-dev10-retry1-20260902.service
dev=/media/jcole75/8T/arc2026-runs/architects_lladamix_s175k_4bit_nvarc_v2_qlora_curve200_arc15_dev10_local3090_retry1_20260902
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_nvarc_v2_qlora_confirm20_local3090_20260902
panel=$repo/docs/experiments/architects_lladamix_nvarc_v2_confirm20_panel_preflight_20260902.json
preparer=$repo/scripts/prepare_architects_lladamix_qlora_confirm20.py
runner=$repo/scripts/run_architects_llada_ttt_curve.py
llada_runner=$repo/src/modules/architects_llada_runner.py
auditor=$repo/scripts/audit_architects_lladamix_qlora_confirm20.py
challenges=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
model=/media/jcole75/8T/arc2026-models/kaggle/dfranzen-lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit-v1/model
overlay=/media/jcole75/8T/arc2026-runtime/lladamix-qlora-py312-cu128-v1/site-packages

say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

require_hash() {
  local expected=$1
  local path=$2
  local actual
  actual=$(sha256sum "$path" | awk '{print $1}')
  [[ "$actual" == "$expected" ]] || {
    say "hash mismatch: $path expected=$expected actual=$actual" >&2
    exit 1
  }
}

while systemctl --user is-active --quiet "$dev_unit"; do
  say "waiting for immutable development audit"
  sleep 10
done

require_hash 2f63a0ada827a7cff17eb50fe1e7de415da533225359ac91fde1e21c455c19cd "$panel"
require_hash 021fae10467ce66c4b3b3369ab33d9a2cf6410706bf566a9df66a68f9a9082a8 "$preparer"
require_hash 3b414b8503328d39adce9289bef05015b20d90ee3f3f2ffaa64b719180a52df7 "$runner"
require_hash 1ac997224af25ca294c3f706f642a5b2c10dd96c9166de052970035480c4f1ea "$llada_runner"
require_hash a677069f54baa80a7c78a966c27246f75f0c6ef2b33173cbe5da01df437bed55 "$auditor"
require_hash eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 "$challenges"
require_hash a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 "$solutions"
require_hash ed20baa6e50396c10141ea65770714bf58164d5e819e39d3915a497f5f050c68 "$dev/plan.json"

[[ -f "$dev/AUDIT_COMPLETE" && -f "$dev/AUDIT.json" ]] || {
  say "development curve did not produce an immutable audit" >&2
  exit 1
}
audit_sha=$(sha256sum "$dev/AUDIT.json" | awk '{print $1}')
[[ "$(tr -d '[:space:]' < "$dev/AUDIT_COMPLETE")" == "$audit_sha" ]] || {
  say "development audit marker drift" >&2
  exit 1
}
decision=$(jq -r '.decision' "$dev/AUDIT.json")
if [[ "$decision" != ADVANCE_ONE_CHECKPOINT_TO_ARC15_CONFIRM20 ]]; then
  say "development decision=$decision; confirmation correctly skipped"
  exit 0
fi

exec 9>/tmp/arc-local3090-exclusive.lock
flock -n 9 || {
  say "local RTX 3090 ownership lock is already held" >&2
  exit 1
}
mapfile -t compute_pids < <(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
    sed '/^[[:space:]]*$/d'
)
if ((${#compute_pids[@]})); then
  say "refusing occupied RTX 3090; compute PIDs: ${compute_pids[*]}" >&2
  exit 1
fi
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ ! "$free_mib" =~ ^[0-9]+$ ]] || ((free_mib < 22000)); then
  say "insufficient free VRAM: ${free_mib:-unknown} MiB" >&2
  exit 1
fi
root_free_kb=$(df -Pk "$repo" | awk 'NR==2 {print $4}')
archive_free_kb=$(df -Pk /media/jcole75/8T | awk 'NR==2 {print $4}')
((root_free_kb >= 10 * 1024 * 1024)) || { say "less than 10 GiB free on root" >&2; exit 1; }
((archive_free_kb >= 100 * 1024 * 1024)) || { say "less than 100 GiB free on 8T" >&2; exit 1; }
[[ ! -e "$root" ]] || { say "refusing existing confirmation root: $root" >&2; exit 1; }

mkdir -p "$root"
nvidia-smi -q -x > "$root/GPU_BEFORE.xml"
cp "$panel" "$root/panel_preflight.json"

set +e
PYTHONPATH="$repo" /home/jcole75/arc2026/.venv/bin/python "$preparer" \
  --dev-archive "$dev" \
  --panel-preflight "$panel" \
  --challenges "$challenges" \
  --runner "$runner" \
  --output-dir "$root/plans" \
  > >(tee "$root/prepare.log") 2>&1
status=${PIPESTATUS[0]}
set -e
if ((status != 0)); then
  printf '%s\n' "$status" > "$root/FAILED"
  exit "$status"
fi

control_plan=$root/plans/step0_plan.json
candidate_plan=$root/plans/selected_plan.json
control_adapter=$(jq -r '.initial_adapter.path' "$control_plan")
candidate_adapter=$(jq -r '.initial_adapter.path' "$candidate_plan")
selected_step=$(jq -r '.initial_adapter.source_step' "$candidate_plan")

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$overlay:$repo"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/tmp

say "starting matched step0 confirmation arm"
set +e
/home/jcole75/arc2026/.venv/bin/python "$runner" \
  --plan "$control_plan" \
  --challenges "$challenges" \
  --model "$model" \
  --initial-adapter "$control_adapter" \
  --output-dir "$root/step0" \
  > >(tee "$root/step0.log") 2>&1
status=${PIPESTATUS[0]}
set -e
if ((status != 0)); then
  printf '%s\n' "$status" > "$root/FAILED"
  exit "$status"
fi

say "starting matched selected-step${selected_step} confirmation arm"
set +e
/home/jcole75/arc2026/.venv/bin/python "$runner" \
  --plan "$candidate_plan" \
  --challenges "$challenges" \
  --model "$model" \
  --initial-adapter "$candidate_adapter" \
  --output-dir "$root/selected" \
  > >(tee "$root/selected.log") 2>&1
status=${PIPESTATUS[0]}
set -e
nvidia-smi -q -x > "$root/GPU_AFTER.xml" || true
if ((status != 0)); then
  printf '%s\n' "$status" > "$root/FAILED"
  exit "$status"
fi

/home/jcole75/arc2026/.venv/bin/python "$auditor" \
  --root "$root" \
  --control-plan "$control_plan" \
  --candidate-plan "$candidate_plan" \
  --panel-preflight "$panel" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --runner "$runner" \
  | tee "$root/audit.log"

chmod -R a-w "$root"
say "immutable matched confirmation complete: $root"
