#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_exact_kaggle_runtime_smoke_local3090_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_smoke_c7f57c3e_local3090_20260901

[[ ! -e "$root" ]]
[[ -x "$python" ]]
[[ -x "$ptxas" ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == adf0ba845614ef5c830e7a8cdf0c7f4d6e28caa1aecc33cb2bc77ec8d5893b2f ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 3039925112136068d9f505d792f8321f6acb585e41ab10f3ed90e9c3d6cc6e57 ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

mkdir -p "$root"
cp "$plan" "$root/plan.json"
sha256sum "$plan" >"$root/PLAN_SHA256"
sha256sum "$runtime/provenance/installed-requirements.txt" \
  "$runtime/provenance/qwen3.patch" \
  "$runtime/provenance/verified-runtime-identity.json" >"$root/RUNTIME_SHA256SUMS"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

set +e
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
TRITON_PTXAS_PATH="$ptxas" \
PYTHONDONTWRITEBYTECODE=1 \
timeout --signal=TERM --kill-after=60 2400 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$root/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids c7f57c3e \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 1800 \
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
expected = ["c7f57c3e_0"]
assert summary["run_valid"] is True
assert summary["runtime_errors"] == []
assert sorted(summary["expected_result_keys"]) == expected
assert sorted(summary["decoded_result_keys"]) == expected
assert sorted(summary["result_keys"]) == expected
assert summary["train_aug_count"] == 32
losses = [float(value) for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())]
assert len(losses) == 1, losses
assert all(math.isfinite(value) for value in losses), losses
(root / "SMOKE_AUDIT.json").write_text(
    json.dumps({"training_losses": losses, "summary": summary}, indent=2, sort_keys=True) + "\n"
)
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-smoke-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
chmod -R a-w "$root"
