#!/usr/bin/env bash
set -Eeuo pipefail
support=/home/ubuntu/arc2026-staged/opencode-compact-training-support-20260904
runs=/lambda/nfs/east-3/arc2026-drm/runs
output=$runs/opencode_pro_compact_training_pipeline_20260904
unit=arc-opencode-pro-compaction-20260904.service
split=/home/ubuntu/arc2026-staged/opencode-pro-collection16-retry1-20260904/split_manifest.json
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
export PYTHONPATH=$support:/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902/runtime-overlay
[[ ! -e "$output" ]]
mountpoint -q /lambda/nfs/east-3
mkdir "$output"
trap 'rc=$?; if [[ $rc != 0 ]]; then printf "exit_code=%s\n" "$rc" > "$output/FAILED"; fi' EXIT
for _ in $(seq 1 1000); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 10 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
(cd "$support" && sha256sum -c --quiet SHA256SUMS)
python3 - "$runs" "$output" <<'PY'
import json,sys
from pathlib import Path
runs,output=map(Path,sys.argv[1:])
for name in ('phase0','collection16'):
    value={'requests':str(runs/f'opencode_pro_{name}_compaction_requests_20260904'),
           'recheck':str(runs/f'opencode_pro_{name}_compaction_recheck_20260904/report.json'),
           'explanations':str(runs/f'opencode_pro_{name}_compact_explanations_20260904')}
    (output/f'{name}.json').write_text(json.dumps(value)+'\n')
PY
plan=$support/opencode_pro_27b_compression_gate_20260904.json
python3 "$support/build_opencode_compact_sft.py" --source "$output/phase0.json" --source "$output/collection16.json" --split "$split" --plan "$plan" --output "$output/corpus"
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$output/corpus/manifest.json")
if [[ "$status" == NEEDS_MORE_VERIFIED_DATA ]]; then
  date -Is > "$output/NEEDS_MORE_VERIFIED_DATA"
  exit 0
fi
[[ "$status" == READY_FOR_TOKENIZATION ]]
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
tokenizer=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
"$python" "$support/tokenize_opencode_compact_sft.py" --corpus "$output/corpus" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$output/tokens"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
timeout --signal=TERM --kill-after=60 10860 "$python" -u "$support/train_opencode_compact_lora.py" --corpus "$output/corpus" --tokens "$output/tokens" --plan "$plan" --model "$model" --tokenizer "$tokenizer" --output "$output/training"
date -Is > "$output/PIPELINE_COMPLETE"
