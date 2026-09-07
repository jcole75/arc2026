#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/nvarc93k-positive3-gh200b-20260901
root=$repo/eval_out/nvarc93k_positive3_gh200b_20260901
model=/home/ubuntu/arc2026/models/nvarc93k-kagglehub-cache/models/jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1
runtime=/home/ubuntu/arc2026-runtime/nvarc93k-unsloth-py310-v1
bnb=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
py=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
container=qwen38-nvfp4-opencode-taskgroup-c30
task_ids=3dc255db,c7f57c3e,d35bdbdc

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  sudo docker start "$container" >/dev/null 2>&1 || true
  for _ in $(seq 1 120); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
      say 'preserved Qwen vLLM restored healthy'
      return 0
    fi
    sleep 2
  done
  say 'preserved Qwen container restarted but health did not return within 240 seconds'
  return 1
}
on_exit() {
  rc=$?
  trap - EXIT INT TERM
  restore_vllm || true
  exit "$rc"
}
trap on_exit EXIT INT TERM

[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$bundle/docs/experiments/nvarc93k_llada_positive3_gh200b_plan_20260901.json" | cut -d' ' -f1)" == "$(cat "$bundle/PLAN_SHA256")" ]]
[[ "$(sha256sum "$bundle/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb" | cut -d' ' -f1)" == adf0ba845614ef5c830e7a8cdf0c7f4d6e28caa1aecc33cb2bc77ec8d5893b2f ]]
[[ "$(sha256sum "$bundle/scripts/run_nvarc_notebook_local.py" | cut -d' ' -f1)" == c5b77a2d4f0a631e9e6b2f7091e46997e3f0d7888335ddd35c5be1fda22ce199 ]]
[[ "$(sha256sum "$bundle/data/challenges.json" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$bundle/data/solutions.json" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]

declare -A expected=(
  [added_tokens.json]=cf1224e6a594b51a34b8b9ca6c6dce3026683777521f361e37526b8a33258bce
  [config.json]=932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0
  [conversion_summary.json]=1e0e4d3360c956fe4ffa21d1f2c1d1f659098e9aa51a882d1fc1d983fc55c6dc
  [generation_config.json]=fd0abf1e2baa1f9407803a83486767a6e7841164481d750fcaa9b71d31a0ab02
  [model-00001-of-00002.safetensors]=cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab
  [model-00002-of-00002.safetensors]=fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244
  [model.safetensors.index.json]=d2d5b2bffaf2fd27bad4452dfb4d4df80c56a4a77f1ac9c40fdd634845680cd4
  [special_tokens_map.json]=f4f79e08d97f4d1c87f8d89264f525c8789da3b73b3bb55d1e12f692f41a7b1b
  [tokenizer.json]=af6b9e855f9db3192bd9152607708ebd7700b40f9fc5f792a26af70150a96cd5
  [tokenizer_config.json]=e1912aeba4050616cbfe01b34df3f3df2818207eda0056f6eb87c2336936ea90
  [vocab.json]=8141a61e47eceec466524bc178bc9c6d5076b7d1b18b456fbd3fdf66cae57f82
)
for file in "${!expected[@]}"; do
  [[ "$(sha256sum "$model/$file" | cut -d' ' -f1)" == "${expected[$file]}" ]]
done
runtime_sha=$(find "$runtime" -type f -printf '%P\0' | sort -z | while IFS= read -r -d '' file; do printf '%s  %s\n' "$(sha256sum "$runtime/$file" | cut -d' ' -f1)" "$file"; done | sha256sum | cut -d' ' -f1)
[[ "$runtime_sha" == 6a8fc5d621e876b0ce8f50a2c2f33f5ae4c98fa8d5fc6534055554414bd54f29 ]]
[[ -f "$runtime/INSTALL_COMPLETE" ]]

[[ "$(sudo docker inspect -f '{{.State.Running}}' "$container")" == true ]]
curl -fsS http://127.0.0.1:8000/health >/dev/null
metrics=$(curl -fsS http://127.0.0.1:8000/metrics)
grep -Eq 'vllm:num_requests_running\{[^}]*\} 0\.0' <<<"$metrics"
grep -Eq 'vllm:num_requests_waiting\{[^}]*\} 0\.0' <<<"$metrics"

mkdir -p "$root"
cp "$bundle/docs/experiments/nvarc93k_llada_positive3_gh200b_plan_20260901.json" "$root/plan.json"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
cp "$bundle/PLAN_SHA256" "$root/PLAN_SHA256"
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
"$py" - <<'PY' >"$root/RUNTIME.json"
import json, sys
import torch
print(json.dumps({"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda}, sort_keys=True))
PY
date -Is >"$root/STARTED"
say 'all gates passed; stopping only preserved Qwen container for exact NVARC93k run'
sudo docker stop -t 30 "$container" >/dev/null

set +e
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$runtime:$bnb:$bundle/scripts" \
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
timeout --signal=TERM --kill-after=60 5400 \
  "$py" -u "$bundle/scripts/run_nvarc_notebook_local.py" \
    --notebook "$bundle/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb" \
    --extract-dir "$root/extracted" \
    --data-path "$bundle/data/challenges.json" \
    --solutions-path "$bundle/data/solutions.json" \
    --task-ids "$task_ids" \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 4800 \
    >"$root/run.log" 2>&1
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
  printf '%s\n' "$rc" >"$root/FAILED"
  tail -n 120 "$root/run.log" >&2 || true
  exit "$rc"
fi

"$py" - "$root/summary.json" <<'PY'
import json, sys
from pathlib import Path
summary=json.loads(Path(sys.argv[1]).read_text())
expected=["3dc255db_0","c7f57c3e_0","d35bdbdc_0","d35bdbdc_1","d35bdbdc_2"]
assert summary["run_valid"] is True
assert not summary["runtime_errors"]
assert sorted(summary["expected_result_keys"]) == expected
assert sorted(summary["decoded_result_keys"]) == expected
assert sorted(summary["result_keys"]) == expected
PY
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
say 'NVARC93k positive3 source run complete'
