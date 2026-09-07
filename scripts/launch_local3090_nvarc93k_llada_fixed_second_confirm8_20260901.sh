#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_llada_fixed_second_confirm8_local3090_plan_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
audit=$repo/scripts/audit_nvarc93k_llada_positive3_gate.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
llada=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_20260831
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_confirm8_local3090_20260901
audit_root=/media/jcole75/8T/arc2026-runs/nvarc93k_llada_fixed_second_confirm8_local3090_20260901
task_ids=78332cb0,dd6b8c4b,7666fa5d,581f7754,53fb4810,446ef5d2,332f06d7,b6f77b65

[[ ! -e "$root" ]]
[[ ! -e "$audit_root" ]]
[[ -x "$python" ]]
[[ -x "$ptxas" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == 3cbacebc8aafc8ca2e9ad11ef5ed10dc37c3575c5315c3294b0f52c55dca8569 ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$audit" | cut -d' ' -f1)" == c23a45ae93f34b1ab8696a92cbdda915957b06fa6dad62e383da34ae1106f627 ]]
[[ "$(sha256sum "$llada/SHA256SUMS" | cut -d' ' -f1)" == 94f154d597c5bc0e6341636d92ebcabaf03d205f14233b10f90efdb65be51faf ]]
(cd "$llada" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

mkdir -p "$root"
cp "$plan" "$root/plan.json"
sha256sum "$plan" >"$root/PLAN_SHA256"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

set +e
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
TRITON_PTXAS_PATH="$ptxas" \
PYTHONDONTWRITEBYTECODE=1 \
timeout --signal=TERM --kill-after=60 7200 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$root/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids "$task_ids" \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 6600 \
    >"$root/run.log" 2>&1
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
  printf '%s\n' "$rc" >"$root/FAILED"
  exit "$rc"
fi

"$python" - "$root" <<'PY'
import json
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text())
tasks = ["78332cb0", "dd6b8c4b", "7666fa5d", "581f7754", "53fb4810", "446ef5d2", "332f06d7", "b6f77b65"]
query_counts = {"78332cb0": 2, "dd6b8c4b": 2, "7666fa5d": 1, "581f7754": 2, "53fb4810": 1, "446ef5d2": 2, "332f06d7": 1, "b6f77b65": 3}
expected = sorted(f"{task}_{index}" for task in tasks for index in range(query_counts[task]))
assert summary["run_valid"] is True
assert summary["runtime_errors"] == []
assert sorted(summary["expected_result_keys"]) == expected
assert sorted(summary["decoded_result_keys"]) == expected
assert sorted(summary["result_keys"]) == expected
assert summary["train_aug_count"] == 32
losses = [float(value) for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())]
assert len(losses) == len(tasks), losses
assert all(math.isfinite(value) for value in losses), losses
(root / "SOURCE_AUDIT.json").write_text(
    json.dumps({"training_losses": losses, "summary": summary}, indent=2, sort_keys=True) + "\n"
)
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-confirm8-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
chmod -R a-w "$root"

"$repo/.venv/bin/python" -u "$audit" \
  --nvarc-run "$root" \
  --llada-archive "$llada" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --merge-policy fixed-second \
  --output-dir "$audit_root" \
  >"$repo/eval_out/nvarc93k_llada_fixed_second_confirm8_audit_20260901.log" 2>&1
