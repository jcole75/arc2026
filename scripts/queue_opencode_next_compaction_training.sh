#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-collection-next16-20260904.service
runs=/lambda/nfs/east-3/arc2026-drm/runs
source_run=$runs/opencode_pro_collection_next16_20260904
bundle=/home/ubuntu/arc2026-staged/opencode-pro-collection-next16-20260904
staged=/home/ubuntu/arc2026-staged
support=$staged/opencode-compact-training-support-20260904
summarizer=$staged/opencode-explanation-recovery-v2-20260904/generate_opencode_compact_explanations.py
output=$runs/opencode_pro_compact_training_pipeline_next16_20260904
requests=$runs/opencode_pro_collection_next16_compaction_requests_20260904
recheck=$runs/opencode_pro_collection_next16_compaction_recheck_20260904
server=qwen38-nvfp4-opencode-taskgroup-c30
started=false
cleanup() { rc=$?; trap - EXIT; if [[ "$started" == true ]]; then sudo docker stop --time 30 "$server" >/dev/null || true; fi; if [[ "$rc" != 0 && -d "$output" ]]; then printf 'exit_code=%s\n' "$rc" > "$output/FAILED"; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for _ in $(seq 1 3000); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 10 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
if [[ ! -d "$source_run" ]]; then echo 'Conditional collection was skipped; no second pipeline needed.'; exit 0; fi
[[ -f "$source_run/PHASE0_COMPLETE" && ! -e "$source_run/FAILED" ]]
[[ ! -e "$output" ]]
mkdir "$output"
python3 "$staged/prepare_opencode_compaction_requests_20260904.py" --run-root "$source_run" --bundle "$bundle" --output "$requests"
python3 "$staged/recheck_opencode_compaction_targets_20260904.py" --requests "$requests" --runtime-bundle "$bundle" --output "$recheck"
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
timeout --signal=TERM --kill-after=30 3600 python3 "$summarizer" --requests "$requests" --recheck "$recheck/report.json" --output "$runs/opencode_pro_collection_next16_compact_explanations_20260904"
timeout --signal=TERM --kill-after=30 2400 python3 "$summarizer" --requests "$runs/opencode_pro_collection16_compaction_requests_20260904" --recheck "$runs/opencode_pro_collection16_compaction_recheck_20260904/report.json" --reuse-formatted-from "$runs/opencode_pro_collection16_compact_explanations_20260904" --output "$runs/opencode_pro_collection16_compact_explanations_v2_20260904"
sudo docker stop --time 30 "$server"
started=false
python3 - "$runs" "$output" <<'PY'
import json,sys
from pathlib import Path
runs,output=map(Path,sys.argv[1:])
for name in ('phase0','collection16','collection_next16'):
    value={'requests':str(runs/f'opencode_pro_{name}_compaction_requests_20260904'),
           'recheck':str(runs/f'opencode_pro_{name}_compaction_recheck_20260904/report.json'),
           'explanations':str(runs/f'opencode_pro_{name}_compact_explanations_20260904')}
    if name=='collection16':value['explanations']=str(runs/'opencode_pro_collection16_compact_explanations_v2_20260904')
    (output/f'{name}.json').write_text(json.dumps(value)+'\n')
PY
(cd "$support" && sha256sum -c --quiet SHA256SUMS)
plan=$support/opencode_pro_27b_compression_gate_20260904.json
python3 "$support/build_opencode_compact_sft.py" --source "$output/phase0.json" --source "$output/collection16.json" --source "$output/collection_next16.json" --split "$bundle/split_manifest.json" --plan "$plan" --output "$output/corpus"
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$output/corpus/manifest.json")
if [[ "$status" == NEEDS_MORE_VERIFIED_DATA ]]; then date -Is > "$output/NEEDS_MORE_VERIFIED_DATA"; exit 0; fi
[[ "$status" == READY_FOR_TOKENIZATION ]]
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
export PYTHONPATH=$support:/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902/runtime-overlay
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
tokenizer=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
"$python" "$support/tokenize_opencode_compact_sft.py" --corpus "$output/corpus" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$output/tokens"
timeout --signal=TERM --kill-after=60 10860 "$python" -u "$support/train_opencode_compact_lora.py" --corpus "$output/corpus" --tokens "$output/tokens" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$output/training"
date -Is > "$output/PIPELINE_COMPLETE"
