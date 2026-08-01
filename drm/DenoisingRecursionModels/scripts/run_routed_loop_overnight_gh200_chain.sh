#!/usr/bin/env bash
set -euo pipefail

# Durable single-GPU chain:
#   1. pretrain the selected routed-loop width-512/c2 candidate on the same
#      80/15/5 pools as the width-1280 program;
#   2. run exact-resume TTT plus AIRV-300 on ARC-2 holdout30; and
#   3. resume the preserved width-1280 optimizer checkpoint to step 500k.
#
# The chain is safe to rerun. Completed checkpoints/evaluations are validated
# and reused, while an immutable protocol manifest rejects changed source,
# data, checkpoints, or settings under the same chain ID.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
CANDIDATE="${DRM_CANDIDATE:-option_clock_film}"

CANDIDATE_TARGET="${DRM_CANDIDATE_TARGET_STEPS:-50000}"
CANDIDATE_BATCH="${DRM_CANDIDATE_BATCH_SIZE:-128}"
TTT_STEPS="${DRM_CANDIDATE_TTT_STEPS:-5000}"
TTT_BATCH="${DRM_CANDIDATE_TTT_BATCH_SIZE:-88}"
AIRV_BATCH="${DRM_CANDIDATE_AIRV_BATCH_SIZE:-396}"
AIRV_VIEWS="${DRM_CANDIDATE_AIRV_VIEWS:-300}"
MAX_ATTEMPTS="${DRM_CHAIN_MAX_ATTEMPTS:-3}"
PREFLIGHT_ONLY="${DRM_PREFLIGHT_ONLY:-0}"

ARC2_DATA="${DRM_ARC2_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
NVARC_POOL="${DRM_NVARC_POOL:-$REMOTE_BASE/data/drm_pool_nvarc_v2_all_seed42}"
MEGA_POOL="${DRM_MEGA_POOL:-$REMOTE_BASE/data/drm_pool_arc_mega_8m_seed1039}"
ARCGEN_POOL="${DRM_ARCGEN_POOL:-$REMOTE_BASE/data/drm_pool_arc_gen_v2_all_seed2036}"

WIDTH1280_CHECKPOINT_DIR="${DRM_WIDTH1280_CHECKPOINT_DIR:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
WIDTH1280_START="${DRM_WIDTH1280_START_STEP:-450000}"
WIDTH1280_TARGET="${DRM_WIDTH1280_TARGET_STEP:-500000}"
WIDTH1280_TOTAL_STEPS="${DRM_WIDTH1280_TOTAL_STEPS:-1600000}"
WIDTH1280_CONFIG="${DRM_WIDTH1280_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached}"

case "$CANDIDATE" in
  option_critic)
    CANDIDATE_PRETRAIN_CONFIG="cfg_pretrain_support_idfree_w512_c2_routed_loop_option_critic_long"
    CANDIDATE_EVAL_CONFIG="cfg_full_ttt_airv_support_w512_c2_routed_loop_option_critic_arc2_eval"
    ;;
  option_clock_film)
    CANDIDATE_PRETRAIN_CONFIG="cfg_pretrain_support_idfree_w512_c2_routed_loop_option_clock_film_long"
    CANDIDATE_EVAL_CONFIG="cfg_full_ttt_airv_support_w512_c2_routed_loop_option_clock_film_arc2_eval"
    ;;
  *)
    echo "DRM_CANDIDATE must be option_critic or option_clock_film" >&2
    exit 2
    ;;
esac

require_positive_integer() {
  local name="$1" value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer, found: $value" >&2
    exit 2
  fi
}

for setting in \
  "$CANDIDATE_TARGET" "$CANDIDATE_BATCH" "$TTT_STEPS" "$TTT_BATCH" \
  "$AIRV_BATCH" "$AIRV_VIEWS" "$MAX_ATTEMPTS" "$WIDTH1280_START" \
  "$WIDTH1280_TARGET" "$WIDTH1280_TOTAL_STEPS"; do
  require_positive_integer "numeric setting" "$setting"
done
if (( WIDTH1280_START >= WIDTH1280_TARGET )); then
  echo "width-1280 target must be greater than its start step" >&2
  exit 2
fi
if (( WIDTH1280_TARGET > WIDTH1280_TOTAL_STEPS )); then
  echo "width-1280 target exceeds its total-step schedule" >&2
  exit 2
fi
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "DRM_PREFLIGHT_ONLY must be 0 or 1, found: $PREFLIGHT_ONLY" >&2
  exit 2
fi
for command_name in flock nvidia-smi; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "required command is unavailable: $command_name" >&2
    exit 1
  fi
done

CHAIN_ID="${DRM_CHAIN_ID:-routed_loop_${CANDIDATE}_w512c2_${CANDIDATE_TARGET}_arc2_overnight_20260728}"
if [[ ! "$CHAIN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "DRM_CHAIN_ID contains unsupported characters: $CHAIN_ID" >&2
  exit 2
fi
CHAIN_ROOT="${DRM_CHAIN_ROOT:-$REMOTE_BASE/runs/$CHAIN_ID}"
CANDIDATE_RUN_ROOT="$CHAIN_ROOT/candidate_pretrain"
CANDIDATE_CHECKPOINT_DIR="$CANDIDATE_RUN_ROOT/checkpoints"
CANDIDATE_RUN_ID="${CHAIN_ID}_pretrain"
CANDIDATE_CHECKPOINT="$CANDIDATE_CHECKPOINT_DIR/step_$CANDIDATE_TARGET"
EVAL_BRANCH="${CANDIDATE}_arc2_muon002_ttt${TTT_STEPS}_airv${AIRV_VIEWS}"
EVAL_MARKER="$REMOTE_BASE/runs/$CHAIN_ID/evals/$EVAL_BRANCH/step_$CANDIDATE_TARGET/PUBLISHED_WANDB"
WIDTH1280_RUN_ROOT="$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from${WIDTH1280_START}_to${WIDTH1280_TARGET}"
WIDTH1280_RUN_ID="drm_w1280_eos1_switchback_from400000_from${WIDTH1280_START}_to${WIDTH1280_TARGET}"
MANIFEST="$CHAIN_ROOT/protocol.json"

for path in \
  "$PYTHON_BIN" \
  "$NVARC_POOL/mixture_manifest.json" \
  "$MEGA_POOL/mixture_manifest.json" \
  "$ARCGEN_POOL/mixture_manifest.json" \
  "$ARC2_DATA/eval_suite_manifest.json" \
  "$WIDTH1280_CHECKPOINT_DIR/step_$WIDTH1280_START"; do
  if [[ ! -s "$path" ]]; then
    echo "required chain input is missing or empty: $path" >&2
    exit 1
  fi
done

mkdir -p "$CHAIN_ROOT" "$CANDIDATE_RUN_ROOT" "$CANDIDATE_CHECKPOINT_DIR"
exec 9>"$CHAIN_ROOT/.chain.lock"
if ! flock -n 9; then
  echo "another worker owns chain ID: $CHAIN_ID" >&2
  exit 1
fi

cd "$ROOT_DIR"
# shellcheck source=/dev/null
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online
export WANDB_RUN_GROUP="$CHAIN_ID"
if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY is unavailable; refusing an offline overnight chain" >&2
  exit 1
fi

write_or_validate_manifest() {
  "$PYTHON_BIN" - \
    "$MANIFEST" "$ROOT_DIR" "$CHAIN_ID" "$CANDIDATE" \
    "$CANDIDATE_PRETRAIN_CONFIG" "$CANDIDATE_EVAL_CONFIG" \
    "$CANDIDATE_TARGET" "$CANDIDATE_BATCH" "$TTT_STEPS" "$TTT_BATCH" \
    "$AIRV_BATCH" "$AIRV_VIEWS" \
    "$NVARC_POOL" "$MEGA_POOL" "$ARCGEN_POOL" "$ARC2_DATA" \
    "$WIDTH1280_CHECKPOINT_DIR/step_$WIDTH1280_START" \
    "$WIDTH1280_START" "$WIDTH1280_TARGET" "$WIDTH1280_TOTAL_STEPS" \
    "$WIDTH1280_CONFIG" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

(
    manifest_text,
    root_text,
    chain_id,
    candidate,
    pretrain_config,
    eval_config,
    candidate_target,
    candidate_batch,
    ttt_steps,
    ttt_batch,
    airv_batch,
    airv_views,
    nvarc_text,
    mega_text,
    arcgen_text,
    arc2_text,
    width_checkpoint_text,
    width_start,
    width_target,
    width_total,
    width_config,
) = sys.argv[1:]
manifest_path = Path(manifest_text)
root = Path(root_text).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_sha256(source_root: Path) -> tuple[str, int]:
    paths = list(source_root.glob("*.py"))
    for directory, suffix in (
        ("models", ".py"),
        ("dataset", ".py"),
        ("evaluators", ".py"),
        ("configs", ".yaml"),
        ("scripts", ".sh"),
        ("scripts", ".py"),
    ):
        paths.extend((source_root / directory).rglob(f"*{suffix}"))
    files = sorted(path for path in paths if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(source_root).as_posix().encode())
        digest.update(b"\0")
        digest.update(file_sha256(path).encode())
        digest.update(b"\0")
    return digest.hexdigest(), len(files)


def fingerprint(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


source_hash, source_count = source_tree_sha256(root)
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    rendered_configs = {}
    for name in (pretrain_config, eval_config, width_config):
        rendered = OmegaConf.to_yaml(
            compose(config_name=name),
            resolve=True,
            sort_keys=True,
        )
        rendered_configs[name] = hashlib.sha256(rendered.encode()).hexdigest()

pool_paths = [Path(nvarc_text), Path(mega_text), Path(arcgen_text)]
data_manifests = [
    fingerprint(path / "mixture_manifest.json") for path in pool_paths
]
arc2_root = Path(arc2_text)
arc2_files = [arc2_root / "eval_suite_manifest.json"]
arc2_files.extend(sorted(arc2_root.glob("*/dataset.json")))
arc2_manifests = [fingerprint(path) for path in arc2_files if path.is_file()]

manifest = {
    "schema_version": 1,
    "chain_id": chain_id,
    "candidate": candidate,
    "candidate_pretrain_config": pretrain_config,
    "candidate_eval_config": eval_config,
    "candidate_target_steps": int(candidate_target),
    "candidate_batch_size": int(candidate_batch),
    "ttt_steps": int(ttt_steps),
    "ttt_batch_size": int(ttt_batch),
    "airv_batch_size": int(airv_batch),
    "airv_views": int(airv_views),
    "pretrain_mixture_weights": [0.80, 0.15, 0.05],
    "pretrain_pool_manifests": data_manifests,
    "arc2_data_path": str(arc2_root.resolve()),
    "arc2_manifests": arc2_manifests,
    "width1280_resume_checkpoint": fingerprint(Path(width_checkpoint_text)),
    "width1280_start_step": int(width_start),
    "width1280_target_step": int(width_target),
    "width1280_total_steps": int(width_total),
    "width1280_config": width_config,
    "source_tree_sha256": source_hash,
    "source_tree_file_count": source_count,
    "composed_config_sha256": rendered_configs,
}
if manifest_path.exists():
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prior != manifest:
        raise SystemExit(
            "immutable overnight-chain protocol mismatch; choose a new "
            "DRM_CHAIN_ID"
        )
else:
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
print(f"[overnight] protocol={manifest_path}")
PY
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for GH200 availability"
    sleep 30
  done
}

validate_checkpoint() {
  local path="$1" expected_step="$2" require_optimizer="$3"
  "$PYTHON_BIN" - "$path" "$expected_step" "$require_optimizer" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
expected = int(sys.argv[2])
require_optimizer = bool(int(sys.argv[3]))
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != expected:
    raise SystemExit(f"{path}: expected step {expected}, found {actual}")
if require_optimizer:
    states = payload.get("optimizer_state_dicts")
    if not isinstance(states, (list, tuple)) or not states:
        raise SystemExit(f"{path}: missing optimizer state")
print(
    f"[overnight] validated checkpoint={path} step={actual} "
    f"optimizer_required={require_optimizer}"
)
PY
}

latest_valid_step() {
  local directory="$1" lower="$2" upper="$3"
  "$PYTHON_BIN" - "$directory" "$lower" "$upper" <<'PY'
from pathlib import Path
import re
import sys
import torch

directory = Path(sys.argv[1])
lower = int(sys.argv[2])
upper = int(sys.argv[3])
valid = []
for path in directory.glob("step_*"):
    match = re.fullmatch(r"step_(\d+)", path.name)
    if not match or not path.is_file() or path.stat().st_size == 0:
        continue
    step = int(match.group(1))
    if not lower <= step <= upper:
        continue
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        states = payload.get("optimizer_state_dicts")
        if int(payload.get("step", -1)) == step and states:
            valid.append(step)
    except Exception:
        continue
print(max(valid, default=lower))
PY
}

run_candidate_pretraining() {
  local start attempt
  if [[ -s "$CANDIDATE_CHECKPOINT" ]] &&
    validate_checkpoint "$CANDIDATE_CHECKPOINT" "$CANDIDATE_TARGET" 1; then
    echo "[overnight] reuse candidate checkpoint=$CANDIDATE_CHECKPOINT"
    return
  fi
  start="$(latest_valid_step "$CANDIDATE_CHECKPOINT_DIR" 0 "$CANDIDATE_TARGET")"
  attempt=1
  while (( attempt <= MAX_ATTEMPTS )); do
    echo \
      "[overnight] candidate pretrain attempt=$attempt start=$start target=$CANDIDATE_TARGET"
    wait_for_gpu
    if DRM_CONFIG_NAME="$CANDIDATE_PRETRAIN_CONFIG" \
      DRM_RUN_ID="$CANDIDATE_RUN_ID" \
      DRM_RUN_ROOT="$CANDIDATE_RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CANDIDATE_CHECKPOINT_DIR" \
      DRM_GLOBAL_BATCH_SIZE="$CANDIDATE_BATCH" \
      DRM_TOTAL_STEPS=2000000 \
      DRM_START_STEP="$start" \
      DRM_STOP_STEP="$CANDIDATE_TARGET" \
      DRM_NVARC_POOL="$NVARC_POOL" \
      DRM_MEGA_POOL="$MEGA_POOL" \
      DRM_ARCGEN_POOL="$ARCGEN_POOL" \
      TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_${CHAIN_ID}" \
        bash "$ROOT_DIR/scripts/run_long_pretrain_chunk.sh" &&
      validate_checkpoint "$CANDIDATE_CHECKPOINT" "$CANDIDATE_TARGET" 1; then
      touch "$CHAIN_ROOT/CANDIDATE_PRETRAIN_COMPLETE"
      return
    fi
    start="$(latest_valid_step "$CANDIDATE_CHECKPOINT_DIR" 0 "$CANDIDATE_TARGET")"
    attempt=$((attempt + 1))
  done
  echo "candidate pretraining failed after $MAX_ATTEMPTS attempts" >&2
  return 1
}

run_candidate_eval() {
  if [[ -e "$EVAL_MARKER" ]]; then
    echo "[overnight] reuse published ARC-2 evaluation=$EVAL_MARKER"
    touch "$CHAIN_ROOT/CANDIDATE_ARC2_EVAL_COMPLETE"
    return
  fi
  wait_for_gpu
  DRM_LONG_GROUP_ID="$CHAIN_ID" \
  DRM_EVAL_CONFIG_NAME="$CANDIDATE_EVAL_CONFIG" \
  DRM_EVAL_DATA_PATH="$ARC2_DATA" \
  DRM_TTT_BATCH_SIZE="$TTT_BATCH" \
  DRM_TTT_ADAPT_EPOCHS="$TTT_STEPS" \
  DRM_TTT_MAX_STEPS="$TTT_STEPS" \
  DRM_TTT_COMPILE=0 \
  DRM_TTT_RESUME=1 \
  DRM_EVAL_BATCH_SIZE="$AIRV_BATCH" \
  DRM_AIRV_VIEWS="$AIRV_VIEWS" \
  DRM_ARCH_CACHE_TAG="${CANDIDATE}_w512c2_arc2" \
    bash "$ROOT_DIR/scripts/run_long_checkpoint_full_eval.sh" \
      "$CANDIDATE_CHECKPOINT" "$EVAL_BRANCH" "$CANDIDATE_TARGET"
  if [[ ! -e "$EVAL_MARKER" ]]; then
    echo "candidate ARC-2 evaluation ended without publication marker" >&2
    return 1
  fi
  touch "$CHAIN_ROOT/CANDIDATE_ARC2_EVAL_COMPLETE"
}

run_width1280_continuation() {
  local start attempt final_checkpoint
  final_checkpoint="$WIDTH1280_CHECKPOINT_DIR/step_$WIDTH1280_TARGET"
  validate_checkpoint \
    "$WIDTH1280_CHECKPOINT_DIR/step_$WIDTH1280_START" \
    "$WIDTH1280_START" 1
  if [[ -s "$final_checkpoint" ]] &&
    validate_checkpoint "$final_checkpoint" "$WIDTH1280_TARGET" 1; then
    echo "[overnight] reuse width-1280 checkpoint=$final_checkpoint"
    touch "$CHAIN_ROOT/WIDTH1280_CONTINUATION_COMPLETE"
    return
  fi
  mkdir -p "$WIDTH1280_RUN_ROOT"
  start="$(
    latest_valid_step \
      "$WIDTH1280_CHECKPOINT_DIR" "$WIDTH1280_START" "$WIDTH1280_TARGET"
  )"
  attempt=1
  while (( attempt <= MAX_ATTEMPTS )); do
    echo \
      "[overnight] width1280 attempt=$attempt start=$start target=$WIDTH1280_TARGET"
    wait_for_gpu
    if DRM_CONFIG_NAME="$WIDTH1280_CONFIG" \
      DRM_RUN_ID="$WIDTH1280_RUN_ID" \
      DRM_RUN_ROOT="$WIDTH1280_RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$WIDTH1280_CHECKPOINT_DIR" \
      DRM_GLOBAL_BATCH_SIZE=128 \
      DRM_TOTAL_STEPS="$WIDTH1280_TOTAL_STEPS" \
      DRM_START_STEP="$start" \
      DRM_STOP_STEP="$WIDTH1280_TARGET" \
      DRM_NVARC_POOL="$NVARC_POOL" \
      DRM_MEGA_POOL="$MEGA_POOL" \
      DRM_ARCGEN_POOL="$ARCGEN_POOL" \
      TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_drm_w1280_c4_b128" \
        bash "$ROOT_DIR/scripts/run_long_pretrain_chunk.sh" &&
      validate_checkpoint "$final_checkpoint" "$WIDTH1280_TARGET" 1; then
      touch "$CHAIN_ROOT/WIDTH1280_CONTINUATION_COMPLETE"
      return
    fi
    start="$(
      latest_valid_step \
        "$WIDTH1280_CHECKPOINT_DIR" "$WIDTH1280_START" "$WIDTH1280_TARGET"
    )"
    attempt=$((attempt + 1))
  done
  echo "width-1280 continuation failed after $MAX_ATTEMPTS attempts" >&2
  return 1
}

write_or_validate_manifest
if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "[overnight] preflight complete; no GPU stage was launched"
  exit 0
fi
run_candidate_pretraining
run_candidate_eval
run_width1280_continuation
touch "$CHAIN_ROOT/COMPLETE"
echo "[$(date -Is)] overnight chain complete root=$CHAIN_ROOT"
