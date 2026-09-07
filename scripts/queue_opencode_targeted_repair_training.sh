#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-next-compaction-training-v2-20260904.service
runs=/lambda/nfs/east-3/arc2026-drm/runs
previous=$runs/opencode_pro_compact_training_pipeline_next16_20260904
root=$runs/opencode_pro_targeted_repair_pipeline_20260904
staged=/home/ubuntu/arc2026-staged
code=$staged/opencode-targeted-repairs-20260904
support=$staged/opencode-compact-training-support-20260904
runtime=$staged/opencode-pro-collection-next16-20260904
server=qwen38-nvfp4-opencode-taskgroup-c30
started=false
cleanup() { rc=$?; trap - EXIT; if [[ "$started" == true ]]; then sudo docker stop --time 30 "$server" >/dev/null || true; fi; if [[ "$rc" != 0 && -d "$root" ]]; then printf 'exit_code=%s\n' "$rc" > "$root/FAILED"; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for _ in $(seq 1 5000); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 10 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
if [[ ! -f "$previous/NEEDS_MORE_VERIFIED_DATA" ]]; then echo 'Prior pipeline admitted training; targeted repair is unnecessary.'; exit 0; fi
[[ ! -e "$root" ]]
mkdir "$root"
python3 "$code/prepare_opencode_failed_program_seeds.py" --requests "$runs/opencode_pro_phase0_compaction_requests_20260904" --requests "$runs/opencode_pro_collection16_compaction_requests_20260904" --requests "$runs/opencode_pro_collection_next16_compaction_requests_20260904" --split "$runtime/split_manifest.json" --output "$root/seeds"
if [[ ! -s "$root/seeds/seeds.jsonl" ]]; then date -Is > "$root/NO_REPAIR_SEEDS"; exit 0; fi
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == false ]]
started=true
sudo docker start "$server"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  sleep 5
done
[[ "$ready" == true ]]
timeout --signal=TERM --kill-after=30 2100 /lambda/nfs/east-3/arc2026-drm/venv/bin/python -u "$code/collect_opencode_targeted_repairs.py" --seeds "$root/seeds" --runtime-bundle "$runtime" --output "$root/repair_collection"
requests=$root/repair_collection/requests
if [[ ! -s "$requests/requests.jsonl" ]]; then date -Is > "$root/NO_REPAIR_TARGETS"; exit 0; fi
python3 "$staged/recheck_opencode_compaction_targets_20260904.py" --requests "$requests" --runtime-bundle "$runtime" --output "$root/recheck"
timeout --signal=TERM --kill-after=30 2400 python3 "$code/generate_opencode_compact_explanations.py" --requests "$requests" --recheck "$root/recheck/report.json" --output "$root/explanations"
sudo docker stop --time 30 "$server"
started=false
python3 - "$root" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);(r/'repair.json').write_text(json.dumps({'requests':str(r/'repair_collection/requests'),'recheck':str(r/'recheck/report.json'),'explanations':str(r/'explanations')})+'\n')
PY
plan=$support/opencode_pro_27b_compression_gate_20260904.json
python3 "$support/build_opencode_compact_sft.py" --source "$previous/phase0.json" --source "$previous/collection16.json" --source "$previous/collection_next16.json" --source "$root/repair.json" --split "$runtime/split_manifest.json" --plan "$plan" --output "$root/corpus"
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$root/corpus/manifest.json")
if [[ "$status" == NEEDS_MORE_VERIFIED_DATA ]]; then date -Is > "$root/NEEDS_MORE_VERIFIED_DATA"; exit 0; fi
[[ "$status" == READY_FOR_TOKENIZATION ]]
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
export PYTHONPATH=$support:/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902/runtime-overlay
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
tokenizer=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
"$python" "$support/tokenize_opencode_compact_sft.py" --corpus "$root/corpus" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$root/tokens"
timeout --signal=TERM --kill-after=60 10860 "$python" -u "$support/train_opencode_compact_lora.py" --corpus "$root/corpus" --tokens "$root/tokens" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$root/training"
date -Is > "$root/PIPELINE_COMPLETE"
