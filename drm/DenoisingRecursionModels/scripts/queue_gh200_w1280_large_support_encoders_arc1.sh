#!/usr/bin/env bash
set -Eeuo pipefail

# Frozen pretrained text encoders feeding the W1280 DRM residual adapter.
# Each encoder uses its own original ARC serialization and tokenizer.  DRM's
# compact grid vocabulary is used only by the separate DRM decoder/output head.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_20260815}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
T5GEMMA_TRANSFORMERS_SITE="${DRM_T5GEMMA_TRANSFORMERS_SITE:-$BASE/../arc2026-t5gemma-longmix/venv/lib/python3.10/site-packages}"
PROMPT_AUDIT="${DRM_PROMPT_AUDIT:-$ROOT/prompt_length_preflight.json}"
PROMPT_AUDIT_SHA256="bca8c72b57fdec9c972367fb7f719e41b5f928ce32d09ad3a27e97fa0e081673"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_1600000}"
SOURCE_SHA256="d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
DATA="${DRM_DATA_PATH:-$BASE/data/arc1_easy24_aug32_codet5_20260815}"
DEPENDENCY="${DRM_DEPENDENCY:-$BASE/runs/drm_w512_support_codet5_arc1easy24_12k_b64_20260815}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_large_support_encoders_arc1easy24_20260815}"
STEPS="${DRM_TTT_MAX_STEPS:-3500}"
BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
POLL_SECONDS="${DRM_QUEUE_POLL_SECONDS:-30}"

declare -A MODEL=(
  [codet5_large]="$BASE/models/codet5_large_20260815"
  [giotto_longt5]="$BASE/models/giotto_longt5_20260815"
  [t5gemma2_1b]="$BASE/models/t5gemma2_1b_longmix_chunk129_merged_20260815"
  [nvarc_qwen4b]="${NVARC_QWEN_MODEL_PATH:-/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139}"
)
declare -A WEIGHT=(
  [codet5_large]="pytorch_model.bin"
  [giotto_longt5]="model.safetensors"
  [t5gemma2_1b]="model.safetensors"
)
declare -A WEIGHT_SHA256=(
  [codet5_large]="c2b6a121f45589a9fd20d618c192cd7253be1ab686139540fb8ed90e2bc7f6ce"
  [giotto_longt5]="48a55bb4f2f6b8451ba8742fd1c886cdc9b80b87ca78846cc8767c847985ba20"
  [t5gemma2_1b]="416e2ceb221f7a0550bdb91fdfa887533940e6097a190ab442452936f55da7b7"
)
T5GEMMA_MERGE_MANIFEST_SHA256="1202e74ebd50fe7d29432748d02d252e1d477d419fbf856596b1a0feae9a3461"
declare -A TOKENIZER_SHA256=(
  [codet5_large]="8be0e4f4c03f6988be7613e7b0f881bc520ddeac930fc8b767c8d0912d8e28a1"
  [giotto_longt5]="51ebb64f38639caf78e735274b349e057913d838e409dd4bd028a9e32ad0fea4"
  [t5gemma2_1b]="fa976611fffefdbe3fdc5274bd97df8a8bfdea63e363815772429064c2894c41"
)
declare -A CONFIG=(
  [codet5_large]="cfg_local_arc1_easy_support_w1280_codet5_large_residual_eval"
  [giotto_longt5]="cfg_local_arc1_easy_support_w1280_giotto_residual_eval"
  [t5gemma2_1b]="cfg_local_arc1_easy_support_w1280_t5gemma2_1b_residual_eval"
  [nvarc_qwen4b]="cfg_local_arc1_easy_support_w1280_nvarc_qwen4b_residual_eval"
)
declare -A PROMPT_FORMAT=(
  [codet5_large]="legacy_codet5"
  [giotto_longt5]="giotto_tokens"
  [t5gemma2_1b]="digits_holdout"
  [nvarc_qwen4b]="nvarc_chat"
)
declare -A ARM_EVAL_BATCH=(
  [codet5_large]="$EVAL_BATCH"
  # LongT5 transient-global attention and the 1B T5Gemma encoder have much
  # steeper prompt-length memory than CodeT5.  Keep AIRV views identical while
  # batching only the independent evaluation rows more conservatively.
  [giotto_longt5]="${DRM_GIOTTO_EVAL_BATCH_SIZE:-64}"
  [t5gemma2_1b]="${DRM_T5GEMMA_EVAL_BATCH_SIZE:-64}"
  [nvarc_qwen4b]="${DRM_QWEN_EVAL_BATCH_SIZE:-32}"
)
ARMS=(codet5_large giotto_longt5 t5gemma2_1b nvarc_qwen4b)

test -x "$PY"
test -s "$T5GEMMA_TRANSFORMERS_SITE/transformers/__init__.py"
test -s "$PROMPT_AUDIT"
test -s "$SOURCE"
test -s "$DATA/train/dataset.json"
test -s "$DATA/test/dataset.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum --check --status
for arm in codet5_large giotto_longt5 t5gemma2_1b; do
  test -s "${MODEL[$arm]}/${WEIGHT[$arm]}"
  test -s "${MODEL[$arm]}/tokenizer.json"
  printf '%s  %s\n' "${WEIGHT_SHA256[$arm]}" "${MODEL[$arm]}/${WEIGHT[$arm]}" | sha256sum --check --status
  printf '%s  %s\n' "${TOKENIZER_SHA256[$arm]}" "${MODEL[$arm]}/tokenizer.json" | sha256sum --check --status
done
test -s "${MODEL[t5gemma2_1b]}/merge_manifest.json"
printf '%s  %s\n' "$T5GEMMA_MERGE_MANIFEST_SHA256" "${MODEL[t5gemma2_1b]}/merge_manifest.json" | sha256sum --check --status
test -s "${MODEL[nvarc_qwen4b]}/model-00001-of-00002.safetensors"
test -s "${MODEL[nvarc_qwen4b]}/model-00002-of-00002.safetensors"
test -s "${MODEL[nvarc_qwen4b]}/model.safetensors.index.json"
test -s "${MODEL[nvarc_qwen4b]}/tokenizer.json"
printf '%s  %s\n' 379de219f74a1402a67d26fe7dcacdacadbf686947e08e41117dd9c884ee4529 "${MODEL[nvarc_qwen4b]}/model-00001-of-00002.safetensors" | sha256sum --check --status
printf '%s  %s\n' 3b8470b83355ccbc527afcb7a77664bd679e63899a80e79169c016658e6b92e0 "${MODEL[nvarc_qwen4b]}/model-00002-of-00002.safetensors" | sha256sum --check --status
printf '%s  %s\n' 932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0 "${MODEL[nvarc_qwen4b]}/config.json" | sha256sum --check --status
printf '%s  %s\n' af6b9e855f9db3192bd9152607708ebd7700b40f9fc5f792a26af70150a96cd5 "${MODEL[nvarc_qwen4b]}/tokenizer.json" | sha256sum --check --status
printf '%s  %s\n' e1912aeba4050616cbfe01b34df3f3df2818207eda0056f6eb87c2336936ea90 "${MODEL[nvarc_qwen4b]}/tokenizer_config.json" | sha256sum --check --status
PYTHONPATH="$ROOT" "$PY" -c \
  'from transformers import LongT5Config, Qwen3Config, T5Config'
PYTHONPATH="$T5GEMMA_TRANSFORMERS_SITE:$ROOT" "$PY" -c \
  'from transformers import T5Gemma2Config'
printf '%s  %s\n' "$PROMPT_AUDIT_SHA256" "$PROMPT_AUDIT" | sha256sum --check --status
"$PY" - "$PROMPT_AUDIT" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
expected = {"codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b"}
if payload.get("query_labels_used") is not False:
    raise SystemExit("prompt-length audit is not query-label-free")
if set(payload.get("arms", {})) != expected:
    raise SystemExit("prompt-length audit arm set is incomplete")
if any(int(arm.get("over_limit_count", -1)) != 0 for arm in payload["arms"].values()):
    raise SystemExit("one or more support prompts exceed their configured limit")
PY

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/QUEUED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

echo "[large-support] queued behind $DEPENDENCY"
while [[ ! -s "$DEPENDENCY/COMPLETE" ]]; do
  if [[ -s "$DEPENDENCY/FAILED" ]]; then
    echo "[large-support] dependency failed: $DEPENDENCY" >&2
    exit 1
  fi
  sleep "$POLL_SECONDS"
done

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then idle_polls=$((idle_polls + 1)); else idle_polls=0; fi
  sleep 5
done

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
export HF_HOME="$BASE/cache/huggingface"
export HF_HUB_CACHE="$BASE/cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"
export WANDB_DIR="$BASE/cache/wandb"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR"

contract_files=(
  finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py
  initialize_codet5_residual_from_checkpoint.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py
  configs/arch/drm_support_w1280_c4.yaml
  configs/arch/drm_support_w1280_c4_codet5_residual.yaml
  configs/arch/drm_support_w1280_c4_codet5_large_residual.yaml
  configs/arch/drm_support_w1280_c4_giotto_residual.yaml
  configs/arch/drm_support_w1280_c4_t5gemma2_1b_residual.yaml
  configs/arch/drm_support_w1280_c4_nvarc_qwen4b_residual.yaml
  configs/cfg_local_arc1_easy_support_w1280_halt_detached_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_codet5_large_residual_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_giotto_residual_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_t5gemma2_1b_residual_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_nvarc_qwen4b_residual_eval.yaml
  prompt_length_preflight.json
  scripts/merge_t5gemma_longmix_encoder.py
  scripts/queue_gh200_w1280_large_support_encoders_arc1.sh
)
contract_temporary="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_temporary"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_temporary" || {
    echo "[large-support] immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_temporary"
else
  mv "$contract_temporary" "$RUN/source_contract.sha256"
fi

if [[ -s "$RUN/prompt_length_preflight.json" ]]; then
  cmp --silent "$PROMPT_AUDIT" "$RUN/prompt_length_preflight.json" || {
    echo "[large-support] immutable prompt-length audit changed" >&2
    exit 1
  }
else
  cp "$PROMPT_AUDIT" "$RUN/prompt_length_preflight.json"
fi

"$PY" - "$RUN/program_manifest.json" "$SOURCE" "$DATA" "$DEPENDENCY" "$STEPS" "$BATCH" "$T5GEMMA_TRANSFORMERS_SITE" "$RUN/prompt_length_preflight.json" "$PROMPT_AUDIT_SHA256" \
  "${MODEL[codet5_large]}" "${WEIGHT_SHA256[codet5_large]}" "${TOKENIZER_SHA256[codet5_large]}" \
  "${MODEL[giotto_longt5]}" "${WEIGHT_SHA256[giotto_longt5]}" "${TOKENIZER_SHA256[giotto_longt5]}" \
  "${MODEL[t5gemma2_1b]}" "${WEIGHT_SHA256[t5gemma2_1b]}" "${TOKENIZER_SHA256[t5gemma2_1b]}" "$T5GEMMA_MERGE_MANIFEST_SHA256" \
  "${MODEL[nvarc_qwen4b]}" \
  "379de219f74a1402a67d26fe7dcacdacadbf686947e08e41117dd9c884ee4529" \
  "3b8470b83355ccbc527afcb7a77664bd679e63899a80e79169c016658e6b92e0" \
  "932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0" \
  "af6b9e855f9db3192bd9152607708ebd7700b40f9fc5f792a26af70150a96cd5" \
  "e1912aeba4050616cbfe01b34df3f3df2818207eda0056f6eb87c2336936ea90" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

(
    path, source, data, dependency, steps, batch, t5gemma_transformers_site,
    prompt_audit_path, prompt_audit_sha256,
    codet5_path, codet5_weight_sha, codet5_tokenizer_sha,
    giotto_path, giotto_weight_sha, giotto_tokenizer_sha,
    t5gemma_path, t5gemma_weight_sha, t5gemma_tokenizer_sha,
    t5gemma_merge_manifest_sha,
    qwen_path, qwen_weight_1_sha, qwen_weight_2_sha, qwen_config_sha,
    qwen_tokenizer_sha, qwen_tokenizer_config_sha,
) = sys.argv[1:]
runtime_probe = (
    "import json, sys, torch, transformers; "
    "print(json.dumps({'python': sys.executable, 'torch': torch.__version__, "
    "'transformers': transformers.__version__, 'transformers_file': transformers.__file__}))"
)
default_runtime = json.loads(
    subprocess.check_output([sys.executable, "-c", runtime_probe], text=True)
)
t5gemma_environment = os.environ.copy()
t5gemma_environment["PYTHONPATH"] = (
    f"{Path(t5gemma_transformers_site).resolve()}:{Path.cwd()}"
)
t5gemma_runtime = json.loads(
    subprocess.check_output(
        [sys.executable, "-c", runtime_probe],
        text=True,
        env=t5gemma_environment,
    )
)
payload = {
    "format_version": 1,
    "experiment": "w1280_large_original_support_encoders_arc1easy24",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip(),
    "source_checkpoint": str(Path(source).resolve()),
    "dataset": str(Path(data).resolve()),
    "dependency": str(Path(dependency).resolve()),
    "arms": {
        "codet5_large": {
            "model_path": str(Path(codet5_path).resolve()),
            "weight_sha256": codet5_weight_sha,
            "tokenizer_sha256": codet5_tokenizer_sha,
            "input_encoding": "original CodeT5 legacy serialization and tokenizer",
        },
        "giotto_longt5": {
            "model_path": str(Path(giotto_path).resolve()),
            "weight_sha256": giotto_weight_sha,
            "tokenizer_sha256": giotto_tokenizer_sha,
            "input_encoding": "original Giotto special-token serialization and tokenizer",
        },
        "t5gemma2_1b": {
            "model_path": str(Path(t5gemma_path).resolve()),
            "weight_sha256": t5gemma_weight_sha,
            "tokenizer_sha256": t5gemma_tokenizer_sha,
            "merge_manifest": str((Path(t5gemma_path) / "merge_manifest.json").resolve()),
            "merge_manifest_sha256": t5gemma_merge_manifest_sha,
            "input_encoding": "original numeric-character serialization and tokenizer",
        },
        "nvarc_qwen4b": {
            "model_path": str(Path(qwen_path).resolve()),
            "weight_sha256": [qwen_weight_1_sha, qwen_weight_2_sha],
            "config_sha256": qwen_config_sha,
            "tokenizer_sha256": qwen_tokenizer_sha,
            "tokenizer_config_sha256": qwen_tokenizer_config_sha,
            "input_encoding": "original NVARC Qwen chat-grid serialization and 16-token tokenizer",
            "pooling": "last non-padding causal hidden state",
        },
    },
    "decoder_contract": "separate DRM grid decoder; pretrained text backbones are used only for support conditioning, never as the DRM output decoder",
    "prompt_length_audit": {
        "path": str(Path(prompt_audit_path).resolve()),
        "sha256": prompt_audit_sha256,
        "query_labels_used": False,
        "all_prompts_within_configured_limits": True,
    },
    "runtime": {
        "default": default_runtime,
        "t5gemma2_1b": {
            **t5gemma_runtime,
            "transformers_site": str(Path(t5gemma_transformers_site).resolve()),
        },
    },
    "ttt_steps": int(steps),
    "optimizer_batch": int(batch),
    "airv_views": 32,
    "target_tuned": True,
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
target = Path(path)
if target.exists() and target.read_text(encoding="utf-8") != text:
    raise SystemExit("immutable program manifest changed")
if not target.exists():
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
print(text, end="")
PY

if [[ ! -s "$RUN/nvarc_qwen4b_smoke.json" ]]; then
  echo "[large-support] smoke-test NVARC Qwen3-4B causal support branch"
  "$PY" - "${MODEL[nvarc_qwen4b]}" "$RUN/nvarc_qwen4b_smoke.json" <<'PY'
import json
import os
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

from models.codet5_support import CodeT5SupportEncoder

model_path, output_path = sys.argv[1:]
tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True, use_fast=True, trust_remote_code=True
)
prompt = (
    "<|im_start|>user\n01\n23<|im_end|><|im_start|>assistant\n"
    "32\n10<|im_end|><|im_start|>user\n456<|im_end|>"
    "<|im_start|>assistant\n"
)
tokenized = tokenizer(prompt, return_tensors="pt")
device = torch.device("cuda")
support = CodeT5SupportEncoder(
    model_path=model_path,
    hidden_size=1280,
    freeze=True,
    encoder_dtype="bfloat16",
    zero_init_output=True,
    pooling="last",
).to(device).eval()
with torch.inference_mode():
    output = support(
        tokenized["input_ids"].to(device),
        tokenized["attention_mask"].to(device),
        torch.ones(1, dtype=torch.bool, device=device),
    )
if output.shape != (1, 1280) or not bool(torch.isfinite(output).all()):
    raise SystemExit(f"invalid Qwen support output: {tuple(output.shape)}")
if int(torch.count_nonzero(output)) != 0:
    raise SystemExit("zero-start Qwen support projection is not exactly zero")
payload = {
    "status": "complete",
    "model_path": str(Path(model_path).resolve()),
    "token_count": int(tokenized["input_ids"].shape[1]),
    "pooling": support.pooling,
    "encoder_parameter_count": sum(
        parameter.numel() for parameter in support.encoder.parameters()
    ),
    "projection_parameter_count": sum(
        parameter.numel()
        for name, parameter in support.named_parameters()
        if not name.startswith("encoder.")
    ),
    "output_shape": list(output.shape),
    "zero_start_verified": True,
}
target = Path(output_path)
temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, target)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
fi

initialize_arm() {
  local arm="$1"
  local root="$RUN/sources/$arm"
  if [[ -s "$root/conversion_manifest.json" ]]; then return; fi
  if [[ -e "$root" ]]; then
    echo "[large-support] incomplete source root: $root" >&2
    return 1
  fi
  "$PY" -u initialize_codet5_residual_from_checkpoint.py \
    --source "$SOURCE" \
    --output-root "$root" \
    --data-path "$DATA" \
    --config-name "${CONFIG[$arm]}" \
    --codet5-model-path "${MODEL[$arm]}" \
    --seed 42
}

set_arm_runtime() {
  local arm="$1"
  if [[ "$arm" == "t5gemma2_1b" ]]; then
    export PYTHONPATH="$T5GEMMA_TRANSFORMERS_SITE:$ROOT"
  else
    export PYTHONPATH="$ROOT"
  fi
}

update_summary() {
  "$PY" - "$RUN" "$STEPS" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps, batch = map(int, sys.argv[2:])
rows = []
for arm in ("codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b"):
    metrics_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    if not metrics_path.is_file() or not report_path.is_file():
        continue
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    conversion = json.loads(
        (root / "sources" / arm / "conversion_manifest.json").read_text(encoding="utf-8")
    )
    metrics = evaluation["metrics"]
    rows.append({
        "arm": arm,
        "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
        "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
        "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
        "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
        "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
        "evaluation_seconds": evaluation["benchmark"]["evaluation_seconds"],
        "metrics_path": str(metrics_path),
        "total_parameter_count": conversion["total_parameter_count"],
        "trainable_parameter_count": conversion["trainable_parameter_count"],
        "frozen_encoder_parameter_count": conversion["frozen_encoder_parameter_count"],
        "support_projection_parameter_count": conversion["support_projection_parameter_count"],
    })
summary = {
    "format_version": 1,
    "status": "complete" if len(rows) == 4 else "running",
    "experiment": "w1280_large_original_support_encoders_arc1easy24",
    "protocol": {"ttt_steps": steps, "optimizer_batch": batch, "airv_views": 32, "target_tuned": True},
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
}

run_arm() {
  local arm="$1"
  set_arm_runtime "$arm"
  initialize_arm "$arm"
  local source="$RUN/sources/$arm/step_1600000"
  local adapt="$RUN/checkpoints/$arm"
  local results="$RUN/results/$arm"
  local checkpoint="$adapt/step_${STEPS}"
  local metrics="$results/step_${STEPS}/metrics.json"
  local eval_batch="${ARM_EVAL_BATCH[$arm]}"
  mkdir -p "$adapt" "$results"

  if [[ ! -s "$checkpoint" ]]; then
    local resume_args=()
    [[ -s "$adapt/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[large-support] train arm=$arm format=${PROMPT_FORMAT[$arm]} steps=$STEPS"
    "$PY" -u finetune_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$source" \
      --data-path "$DATA" \
      --output-dir "$adapt" \
      --adapt-epochs "$STEPS" \
      --max-steps "$STEPS" \
      --log-every 25 \
      --checkpoint-every 500 \
      --recovery-keep 3 \
      --ema-snapshot-steps 2500 "$STEPS" \
      --ema-rate 0.999 \
      --wandb-mode disabled \
      "${resume_args[@]}" \
      "arch.support_codet5_model_path=${MODEL[$arm]}" \
      global_batch_size="$BATCH" \
      seed=0 optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500 \
      lr_min_ratio=0.1 weight_decay=0.1 \
      support_aux_loss=none support_aux_weight=0.0 \
      augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi

  if [[ ! -s "$metrics" ]]; then
    echo "[large-support] evaluate arm=$arm AIRV-32 batch=$eval_batch"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$checkpoint" \
      --output-dir "$results" \
      --step "$STEPS" \
      "arch.support_codet5_model_path=${MODEL[$arm]}" \
      global_batch_size="$eval_batch" \
      "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" \
      eval_seed=20260815
  fi
  printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/$arm.COMPLETE"
  update_summary
}

for arm in "${ARMS[@]}"; do run_arm "$arm"; done
"$PY" - "$RUN/summary.json" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "complete" or len(payload.get("rows", [])) != 4:
    raise SystemExit("large-support summary is incomplete")
PY
printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[large-support] complete summary=$RUN/summary.json"
