#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_trainaug16_positive3_local3090_plan_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
audit=$repo/scripts/audit_nvarc_training_augmentation_ab.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
baseline=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_positive3_local3090_20260901
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_trainaug16_positive3_local3090_20260901
audit_root=/media/jcole75/8T/arc2026-runs/nvarc93k_trainaug16_positive3_ab_local3090_20260901
task_ids=3dc255db,c7f57c3e,d35bdbdc

[[ ! -e "$root" ]]
[[ ! -e "$audit_root" ]]
[[ -x "$python" ]]
[[ -x "$ptxas" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == 14424b676768aaf05b9a6f4b73e07fabb58a0ca647181636c0ee77a55cf1accc ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$audit" | cut -d' ' -f1)" == 8647377a5129ca0a7b4f4f36263e05ae6a232629fd8af617ca2ae9fb1550511c ]]
[[ "$(sha256sum "$baseline/SHA256SUMS" | cut -d' ' -f1)" == 70457681616076915779014f418bdfdf14af0a01bf69691789c1ca382e8921dd ]]
(cd "$baseline" && sha256sum -c --quiet SHA256SUMS)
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
timeout --signal=TERM --kill-after=60 3600 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$root/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids "$task_ids" \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 3000 \
    --train-aug-permute-n 2 \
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
expected = ["3dc255db_0", "c7f57c3e_0", "d35bdbdc_0", "d35bdbdc_1", "d35bdbdc_2"]
assert summary["run_valid"] is True
assert summary["runtime_errors"] == []
assert sorted(summary["expected_result_keys"]) == expected
assert sorted(summary["decoded_result_keys"]) == expected
assert sorted(summary["result_keys"]) == expected
assert summary["train_aug_count"] == 16
losses = [float(value) for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())]
assert len(losses) == 3, losses
assert all(math.isfinite(value) for value in losses), losses
(root / "SOURCE_AUDIT.json").write_text(
    json.dumps({"training_losses": losses, "summary": summary}, indent=2, sort_keys=True) + "\n"
)
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-trainaug16-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
chmod -R a-w "$root"

"$python" -u "$audit" \
  --baseline-run "$baseline" \
  --candidate-run "$root" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --output-dir "$audit_root" \
  --minimum-speedup 1.15
