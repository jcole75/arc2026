#!/usr/bin/env bash
set -Eeuo pipefail

# Width-1280 step-1.6M staged TTT search on the fixed ARC-1.5 hard20 plus
# ARC-AGI-2 holdout30 development suite. Cheap capacity probes precede quality
# work. TTT uses a step-budgeted online stream: complete support groups are
# packed atomically, every target is supervised against all other support
# pairs, and each revisit draws a fresh D4/color/translation view. Stored
# duplicate views are used only for AIRV inference. Full 100/120 evaluation is
# deliberately outside this screening launcher.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_step1600k_fullsuite_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$SOURCE_ROOT/step_1600000}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811}"
DATA0="${DRM_DATA0:-$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810}"
DATA8="${DRM_DATA8:-$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810}"
DATA32="${DRM_DATA32:-$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810}"
CONFIG="${DRM_CONFIG:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval}"
EVAL_SEED="${DRM_EVAL_SEED:-20260810}"
SPEED_BATCHES="${DRM_SPEED_BATCHES:-32 48 64 80 96 112 128}"
EVAL_BATCHES="${DRM_EVAL_BATCHES:-128 192 256 384}"
WANDB_MODE="${DRM_WANDB_MODE:-online}"
WAIT_SECONDS="${DRM_WAIT_SECONDS:-60}"
HEADROOM_GIB="${DRM_HEADROOM_GIB:-86.0}"
SCREEN_EXAMPLES=12500
FINAL_EXAMPLES=25100

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another width-1280 dev50 sweep owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

for path in "$PY" "$ROOT/finetune_checkpoint.py" "$ROOT/evaluate_checkpoint.py"; do
  test -e "$path" || { echo "missing dependency: $path" >&2; exit 1; }
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_DIR="$RUN/wandb"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$WANDB_DIR"
source "$BASE/secrets.env" 2>/dev/null || true

# CPU-only static/config preflight runs immediately, while pretraining still
# owns the card.  This catches drift before the GPU handoff.
"$PY" - "$ROOT" "$CONFIG" <<'PY_CONFIG'
from pathlib import Path
import sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root, name = Path(sys.argv[1]), sys.argv[2]
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name=name)
assert int(cfg.arch.hidden_size) == 1280
assert int(cfg.arch.H_cycles) == 3
assert int(cfg.arch.L_cycles) == 4
assert int(cfg.arch.L_layers) == 2
assert bool(cfg.arch.support_context)
assert bool(cfg.arch.halt_loss_backprop_to_backbone) is False
prefixes = OmegaConf.to_container(cfg.evaluators[0].task_group_prefixes)
assert prefixes == {
    "arc15_hard20": "arc15_hard20::",
    "arc2_holdout30": "arc2_holdout30::",
}
print("verified width-1280 dev50 composed config")
PY_CONFIG

# Prove the actual online TTT loader and augmentation semantics before this
# waiter can claim the GPU.  This is intentionally CPU-only and may run while
# pretraining still owns the card.
"$PY" -m py_compile finetune_checkpoint.py puzzle_dataset.py \
  scripts/audit_ttt_data_separation.py scripts/audit_ttt_eval_lineage.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_puzzle_augmentation.py \
  tests/test_online_ttt_protocol.py \
  tests/test_audit_ttt_data_separation.py \
  tests/test_audit_ttt_eval_lineage.py \
  tests/test_w1280_step1600k_fullsuite_launcher.py
SEPARATION_AUDIT="$RUN/ttt_data_separation_audit.json"
"$PY" scripts/audit_ttt_data_separation.py \
  --finetune-source "$ROOT/finetune_checkpoint.py" \
  --data-root "$DATA0" --output "$SEPARATION_AUDIT" >/dev/null
"$PY" - "$SEPARATION_AUDIT" <<'PY_SEPARATION'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="pass"
assert x["adaptation_split"]=="train" and x["adaptation_test_set_mode"] is False
assert x["train_rows"]==174 and x["test_query_rows"]==70
assert x["query_labels_loaded_by_adaptation"] is False
PY_SEPARATION

pretrain_python_active() {
  local pid comm
  while read -r pid; do
    test -n "$pid" || continue
    comm="$(cat "/proc/$pid/comm" 2>/dev/null || true)"
    case "$comm" in
      python|python3|python3.*) return 0 ;;
    esac
  done < <(pgrep -f '[p]retrain[.]py.*w1280' || true)
  return 1
}
# A tmux server retains its original `new-session ... pretrain.py ... w1280`
# argv even after the training pane exits. Filtering by /proc comm prevents
# that historical command line from holding this handoff forever.
while test ! -s "$SOURCE" || pretrain_python_active; do
  echo "[$(date -Is)] waiting for completed width-1280 step-1.6M checkpoint"
  sleep "$WAIT_SECONDS"
done

for data in "$DATA0" "$DATA8" "$DATA32"; do
  test -s "$data/eval_suite_manifest.json" || {
    echo "missing dev50 manifest: $data" >&2; exit 1;
  }
done
"$PY" - "$DATA0" "$DATA8" "$DATA32" <<'PY_DEV50_DATA'
import json, sys
from pathlib import Path

roots = [Path(path) for path in sys.argv[1:]]
for root, budget in zip(roots, (0, 8, 32)):
    manifest = json.load(open(root / "eval_suite_manifest.json"))
    assert manifest["num_aug"] == budget
    assert manifest["seed"] == 20260810
    assert manifest["task_groups"]["arc15_hard20"]["tasks"] == 20
    assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30
PY_DEV50_DATA

# The model/loss implementation must be the code snapshotted by pretraining,
# even though the orchestration/evaluator comes from the newer isolated tree.
cmp "$ROOT/models/recursive_reasoning/rm.py" "$SOURCE_ROOT/rm.py"
cmp "$ROOT/models/losses.py" "$SOURCE_ROOT/losses.py"

"$PY" - "$SOURCE" "$SOURCE_ROOT/all_config.yaml" "$DATA0/eval_suite_manifest.json" \
  "$RUN/protocol.json" "$SEPARATION_AUDIT" "$ROOT/puzzle_dataset.py" \
  "$HEADROOM_GIB" "$SPEED_BATCHES" "$EVAL_BATCHES" <<'PY_PROTOCOL'
import hashlib, json, sys
from pathlib import Path
import torch, yaml
from puzzle_dataset import allocate_weighted_batch_sizes

source, config_path, manifest_path, output = map(Path, sys.argv[1:5])
separation_path, dataset_source = map(Path, sys.argv[5:7])
headroom_gib, speed_batches, eval_batches = sys.argv[7:]
payload = torch.load(source, map_location="cpu", weights_only=False)
assert int(payload["step"]) == 1_600_000
cfg = yaml.safe_load(config_path.read_text())
assert cfg["arch"]["hidden_size"] == 1280
assert cfg["arch"]["support_context"] is True
assert cfg["support_aux_loss"] == "none" and float(cfg["support_aux_weight"]) == 0
assert cfg["optimizer"] == "adam_atan2"
expected_pool_names = [
    "drm_pool_nvarc_v2_all_seed42",
    "drm_pool_arc_mega_8m_seed1039",
    "drm_pool_arc_gen_v2_all_seed2036",
]
data_paths = [Path(path) for path in cfg["data_paths"]]
assert [path.name for path in data_paths] == expected_pool_names
requested_weights = [float(value) for value in cfg["data_sampling_weights"]]
assert requested_weights == [0.80, 0.15, 0.05]
sampling_weight_unit = cfg.get("data_sampling_weight_unit") or "family"
assert sampling_weight_unit in {"family", "example"}
assert int(cfg["global_batch_size"]) == 128
pool_metadata_paths = [path / "train" / "dataset.json" for path in data_paths]
mean_examples = [
    float(json.loads(path.read_text())["mean_puzzle_examples"])
    for path in pool_metadata_paths
]
allocation_means = mean_examples if sampling_weight_unit == "family" else [1.0] * len(data_paths)
realized_batch_quota = allocate_weighted_batch_sizes(
    int(cfg["global_batch_size"]), requested_weights, allocation_means
)
assert realized_batch_quota == [106, 17, 5]
realized_example_fractions = [
    count / int(cfg["global_batch_size"]) for count in realized_batch_quota
]
manifest = json.loads(manifest_path.read_text())
separation = json.loads(separation_path.read_text())
assert separation["status"] == "pass"
assert separation["adaptation_split"] == "train"
assert separation["adaptation_test_set_mode"] is False
assert separation["train_rows"] == 174 and separation["test_query_rows"] == 70
assert separation["query_labels_loaded_by_adaptation"] is False
assert manifest["num_aug"] == 0 and manifest["seed"] == 20260810
assert manifest["task_groups"] == {
    "arc15_hard20": {"tasks": 20, "support_pairs": 80, "query_outputs": 20},
    "arc2_holdout30": {"tasks": 30, "support_pairs": 94, "query_outputs": 50},
}
h = hashlib.sha256(source.read_bytes()).hexdigest()
record = {
    "schema_version": 1,
    "source_checkpoint": str(source),
    "source_step": 1_600_000,
    "source_sha256": h,
    "source_optimizer": cfg["optimizer"],
    "pretraining_pool_names": expected_pool_names,
    "pretraining_requested_sampling_weights": requested_weights,
    "pretraining_sampling_weight_unit": sampling_weight_unit,
    "pretraining_pool_mean_examples": mean_examples,
    "pretraining_pool_metadata_sha256": [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in pool_metadata_paths
    ],
    "pretraining_realized_batch_quota": realized_batch_quota,
    "pretraining_realized_example_fractions": realized_example_fractions,
    "pretraining_mixture_disclosure": (
        "requested weights are interpreted in the recorded sampling unit; "
        "realized example fractions are authoritative"
    ),
    "tasks": 50,
    "queries": 70,
    "ttt_data": "identity support records; step-budgeted complete-group dynamic online augmentation",
    "ttt_protocol": {
        "epochs": 1,
        "holdout": "each support pair against every other pair from the same task",
        "complete_puzzle_batches": True,
        "stored_augmented_replay": False,
        "query_labels_loaded": False,
        "task_shared_augmentation_components": ["dihedral", "color_permutation"],
        "pair_shared_augmentation_components": ["input_output_translation"],
    },
    "augmentation_implementation": str(dataset_source),
    "augmentation_implementation_sha256": hashlib.sha256(dataset_source.read_bytes()).hexdigest(),
    "ttt_data_separation_audit": str(separation_path),
    "ttt_data_separation_audit_sha256": hashlib.sha256(separation_path.read_bytes()).hexdigest(),
    "augmentation_flags": ["dihedral", "color", "translate"],
    "capacity_speed_batches": [int(x) for x in speed_batches.split()],
    "inference_speed_batches": [int(x) for x in eval_batches.split()],
    "headroom_gib": float(headroom_gib),
    "optimizer_screen_effective_examples": 12_500,
    "formal_max_effective_examples": 25_100,
    "optimizer_lr_screen": [
        {"arm": "adamatan_3e5", "optimizer": "adam_atan2", "lr": 3e-5, "warmup": 50},
        {"arm": "adamatan_6e5", "optimizer": "adam_atan2", "lr": 6e-5, "warmup": 50},
        {"arm": "adamatan_1e4_warm50", "optimizer": "adam_atan2", "lr": 1e-4, "warmup": 50},
        {"arm": "adamatan_1e4_const", "optimizer": "adam_atan2", "lr": 1e-4, "warmup": 0},
        {"arm": "adamw_3e5", "optimizer": "adamw", "lr": 3e-5, "warmup": 50},
        {"arm": "adamw_1e4", "optimizer": "adamw", "lr": 1e-4, "warmup": 50},
        {"arm": "adamw_3e4", "optimizer": "adamw", "lr": 3e-4, "warmup": 50},
        {"arm": "muon_0015", "optimizer": "muon", "muon_lr": 0.0015, "warmup": 50},
        {"arm": "muon_0020", "optimizer": "muon", "muon_lr": 0.0020, "warmup": 50},
        {"arm": "muon_0025", "optimizer": "muon", "muon_lr": 0.0025, "warmup": 50},
    ],
    "selection_disclosure": (
        "optimizer, learning-rate, batch, and step selection uses dev50 labels; "
        "final values are label-informed research estimates, not untouched benchmarks"
    ),
}
text = json.dumps(record, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != text:
    raise SystemExit("immutable protocol mismatch")
output.write_text(text)
print(json.dumps(record, indent=2, sort_keys=True))
PY_PROTOCOL

if test -f "$RUN/W1280_STEP1600K_DEV50_ONLINE_LOO_SWEEP_COMPLETE"; then
  "$PY" - "$RUN/summary.json" "$SOURCE" <<'PY_TERMINAL_RECOVERY'
import json, sys
from pathlib import Path
x=json.load(open(sys.argv[1]))
assert x["status"]=="complete" and Path(sys.argv[2]).is_file()
assert len(x["rows"])==4
assert {r["model"] for r in x["rows"]}=={"source","selected"}
assert {r["airv"] for r in x["rows"]}=={8,32}
assert x["formal_max_target_effective_examples"]==25100
assert 0 < x["selected_effective_ttt_examples"] <= 27000
PY_TERMINAL_RECOVERY
  echo "[$(date -Is)] recovered validated completed width-1280 dev50 sweep"
  exit 0
fi

run_speed_probe() {
  local batch="$1"
  local out="$RUN/capacity/ttt_batch${batch}"
  test -s "$out/finetune_report.json" && return
  test -s "$out/OOM" && return
  if test -s "$out.log" && grep -Eqi \
    'out of memory|OutOfMemoryError|CUDA error.*memory' "$out.log"; then
    printf 'batch=%s status=recovered_from_log\n' "$batch" > "$out/OOM"
    return
  fi
  mkdir -p "$out"
  # An expected OOM is data for this screen, not a launcher failure. Disable
  # the global ERR trap until the probe has been classified, then restore it.
  trap - ERR
  set +e
  env WANDB_MODE=disabled DISABLE_COMPILE=1 \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA0" --output-dir "$out" \
      --online-steps 35 --timing-warmup-steps 10 \
      --record-step-timings --log-every 35 --checkpoint-every 1000 \
      --recovery-keep 1 --ema-rate 0.999 --wandb-mode disabled \
      global_batch_size="$batch" optimizer=adam_atan2 lr=6e-5 \
      lr_warmup_steps=0 lr_min_ratio=1.0 \
      augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
      > "$out.log" 2>&1
  local status=$?
  set -e
  trap blocked ERR INT TERM
  if test "$status" -ne 0; then
    if grep -Eqi 'out of memory|OutOfMemoryError|CUDA error.*memory' "$out.log"; then
      printf 'batch=%s status=%s\n' "$batch" "$status" > "$out/OOM"
    else
      cat "$out.log" >&2
      return "$status"
    fi
  fi
}

mkdir -p "$RUN/capacity"
for batch in $SPEED_BATCHES; do
  run_speed_probe "$batch"
  # Activation memory is monotonic for this ordered sweep. Do not waste GPU
  # time probing larger batches after the first OOM.
  test ! -s "$RUN/capacity/ttt_batch${batch}/OOM" || break
done

"$PY" - "$RUN" "$HEADROOM_GIB" $SPEED_BATCHES <<'PY_TTT_BATCH'
import json, sys
from pathlib import Path
root, limit = Path(sys.argv[1]), float(sys.argv[2])
rows = []
for batch in map(int, sys.argv[3:]):
    path = root / "capacity" / f"ttt_batch{batch}" / "finetune_report.json"
    if not path.is_file():
        rows.append({"batch": batch, "status": "oom"})
        continue
    report = json.loads(path.read_text())
    rows.append({
        "batch": batch,
        "status": "complete",
        "peak_reserved_gib": float(report["memory"]["cuda_peak_reserved_gib"]),
        "examples_per_second": float(report["timing_window"]["examples_per_second"]),
        "mean_effective_batch": (
            float(report["adaptation"]["invocation_effective_examples"])
            / float(report["adaptation"]["invocation_optimizer_steps"])
        ),
    })
safe = [r for r in rows if r["status"] == "complete" and r["peak_reserved_gib"] <= limit]
if not safe: raise SystemExit(f"no safe TTT batch: {rows}")
winner = max(safe, key=lambda r: (r["examples_per_second"], r["batch"]))
result = {"rows": rows, "headroom_limit_gib": limit, "selected_batch": winner["batch"]}
(root / "ttt_batch_selection.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
print(json.dumps(result, indent=2, sort_keys=True))
PY_TTT_BATCH
FAST_BATCH="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/ttt_batch_selection.json")"

# Capacity models are disposable once their reports have fixed the throughput
# choice. Keep reports and selection JSON, but do not carry several redundant
# width-1280 model files through inference screening and formal training.
if ! test -f "$RUN/TTT_CAPACITY_MODEL_CLEANUP_COMPLETE"; then
  find "$RUN/capacity" -type f \
    \( -name 'step_*' -o -name 'training_state_step_*.pt' \) -delete
  touch "$RUN/TTT_CAPACITY_MODEL_CLEANUP_COMPLETE"
fi

# Capacity-only inference screen: each arm processes exactly 1,536 views and
# disables ARC evaluators, so no quality label enters this choice.
for batch in $EVAL_BATCHES; do
  batches=$((1536 / batch))
  test $((batch * batches)) -eq 1536 || continue
  out="$RUN/capacity/eval_batch${batch}"
  metrics="$out/step_1600000/metrics.json"
  test -s "$metrics" && continue
  mkdir -p "$out"
  set +e
  env WANDB_MODE=disabled DISABLE_COMPILE=1 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --output-dir "$out" --step 1600000 \
      global_batch_size="$batch" "data_paths=[$DATA32]" "data_paths_test=[$DATA32]" \
      eval_seed="$EVAL_SEED" max_eval_batches="$batches" evaluators=[] \
      > "$out.log" 2>&1
  status=$?
  set -e
  if test "$status" -ne 0; then
    if grep -Eqi 'out of memory|CUDA error.*memory' "$out.log"; then
      printf 'batch=%s status=%s\n' "$batch" "$status" > "$out/OOM"
    else
      cat "$out.log" >&2; exit "$status"
    fi
  fi
done

"$PY" - "$RUN" "$HEADROOM_GIB" $EVAL_BATCHES <<'PY_EVAL_BATCH'
import json, math, sys
from pathlib import Path
root, limit = Path(sys.argv[1]), float(sys.argv[2]); rows=[]
for batch in map(int, sys.argv[3:]):
    path=root/"capacity"/f"eval_batch{batch}"/"step_1600000"/"metrics.json"
    if not path.is_file():
        rows.append({"batch":batch,"status":"oom"}); continue
    x=json.loads(path.read_text()); sec=float(x["benchmark"]["evaluation_seconds"])
    peak=x["benchmark"].get("cuda_peak_reserved_gib")
    if peak is None or not math.isfinite(float(peak)):
        rows.append({"batch":batch,"status":"missing_memory_metric"}); continue
    rows.append({"batch":batch,"status":"complete","examples_per_second":1536/sec,
                 "peak_reserved_gib":float(peak)})
safe=[r for r in rows if r["status"]=="complete" and r["peak_reserved_gib"] <= limit]
if not safe: raise SystemExit(f"no safe inference batch: {rows}")
winner=max(safe,key=lambda r:(r["examples_per_second"],r["batch"]))
result={"rows":rows,"headroom_limit_gib":limit,
        "selected_batch":winner["batch"],"compute_matched_views":1536}
(root/"eval_batch_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_EVAL_BATCH
EVAL_BATCH="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/eval_batch_selection.json")"

# Produce the immutable source AIRV-8 baseline before any label-informed TTT
# screen. This gives an early zero-shot result and the later formal summary
# reuses the exact checkpoint-bound artifact instead of evaluating it twice.
SOURCE_AIRV8_OUT="$RUN/formal/source/airv8"
SOURCE_AIRV8_METRICS="$SOURCE_AIRV8_OUT/step_1600000/metrics.json"
if test ! -s "$SOURCE_AIRV8_METRICS"; then
  mkdir -p "$SOURCE_AIRV8_OUT"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --output-dir "$SOURCE_AIRV8_OUT" --step 1600000 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA8]" "data_paths_test=[$DATA8]" \
      eval_seed="$EVAL_SEED" "evaluators.0.pass_Ks=[1,2,5,8]" \
      +evaluators.0.save_view_diagnostics=true
fi
"$PY" - "$SOURCE_AIRV8_METRICS" "$SOURCE" <<'PY_SOURCE_AIRV8'
import json, math, sys
from collections import Counter
from pathlib import Path

path, source = map(Path, sys.argv[1:])
payload = json.loads(path.read_text())
assert payload["step"] == 1_600_000 and Path(payload["checkpoint"]) == source
metrics = payload["metrics"]
for group in ("ARC", "ARC/arc15_hard20", "ARC/arc2_holdout30"):
    for cutoff in (1, 2, 5, 8):
        assert math.isfinite(float(metrics[f"{group}/pass@{cutoff}"]))
queries = json.loads(
    (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
)["queries"]
assert len(queries) == 70
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard20": 20, "arc2_holdout30": 50,
}
assert len({row["task_name"] for row in queries}) == 50
PY_SOURCE_AIRV8

train_arm() {
  local arm="$1" batch="$2" steps="$3" optimizer="$4" lr="$5" muon_lr="$6" warmup="$7" ema_rate="$8"
  local out="$RUN/screen/$arm/checkpoints"
  test -s "$out/step_$steps" && return
  mkdir -p "$out"
  args=(
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG"
    --checkpoint "$SOURCE" --data-path "$DATA0" --output-dir "$out"
    --online-steps "$steps" --log-every 50
    --checkpoint-every 500 --recovery-keep 8 --ema-snapshot-steps "$steps"
    --ema-rate "$ema_rate"
    --wandb-mode "$WANDB_MODE" --wandb-project arc2026-drm
    --wandb-run-name "w1280_1600k_${arm}"
    global_batch_size="$batch" optimizer="$optimizer" lr="$lr"
    lr_warmup_steps="$warmup" lr_min_ratio=1.0 weight_decay=0.1
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  )
  if test "$optimizer" = muon; then
    args+=(muon_lr="$muon_lr" muon_momentum=0.95)
  fi
  env DISABLE_COMPILE=1 "${args[@]}"
  test -s "$out/step_$steps"
}

evaluate_screen() {
  local arm="$1" step="$2" checkpoint="$3"
  local out="$RUN/screen/$arm/eval_airv8" metrics="$RUN/screen/$arm/eval_airv8/step_$step/metrics.json"
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$RUN/screen/$arm/checkpoints/finetune_report.json" \
    --eval-data-root "$DATA8" \
    --output "$RUN/screen/$arm/cohort_lineage_audit.json" >/dev/null
  test -s "$metrics" && return
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA8]" "data_paths_test=[$DATA8]" \
      eval_seed="$EVAL_SEED" "evaluators.0.pass_Ks=[1,2,5,8]" \
      +evaluators.0.save_view_diagnostics=true
}

# Quality-check the old batch-32 default against the throughput winner using
# an equal 12.5k-example exposure and the source optimizer family.  This is a
# reduced-suite screen, so 100k presentations would be excessive.
if ! test -f "$RUN/OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE"; then
for batch in 32 "$FAST_BATCH"; do
  steps="$($PY - "$RUN/capacity/ttt_batch${batch}/finetune_report.json" "$SCREEN_EXAMPLES" <<'PY_EXPOSURE_STEPS'
import json, math, sys
x=json.load(open(sys.argv[1]))["adaptation"]
mean=float(x["invocation_effective_examples"])/float(x["invocation_optimizer_steps"])
assert 0 < mean <= int(x["global_batch_size"])
print(math.ceil(int(sys.argv[2])/mean))
PY_EXPOSURE_STEPS
)"
  ema_rate="$($PY -c 'import math,sys; print(math.exp(math.log(0.2)/int(sys.argv[1])))' "$steps")"
  arm="batch${batch}_adamatan6e5"
  train_arm "$arm" "$batch" "$steps" adam_atan2 6e-5 0 50 "$ema_rate"
  evaluate_screen "$arm" "$steps" "$RUN/screen/$arm/checkpoints/step_$steps"
done
fi

"$PY" - "$RUN" 32 "$FAST_BATCH" <<'PY_BATCH_QUALITY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for batch in dict.fromkeys(map(int,sys.argv[2:])):
    probe=json.loads((root/"capacity"/f"ttt_batch{batch}"/"finetune_report.json").read_text())["adaptation"]
    step=__import__("math").ceil(12500/(float(probe["invocation_effective_examples"])/float(probe["invocation_optimizer_steps"])))
    arm=f"batch{batch}_adamatan6e5"
    x=json.loads((root/"screen"/arm/"eval_airv8"/f"step_{step}"/"metrics.json").read_text())["metrics"]
    report=json.loads((root/"screen"/arm/"checkpoints"/"finetune_report.json").read_text())
    rows.append({"arm":arm,"batch":batch,"step":step,
      "ttt_examples":int(report["adaptation"]["invocation_effective_examples"]),
      "pass@1":float(x["ARC/pass@1"]),"pass@2":float(x["ARC/pass@2"]),
      "pass@8":float(x["ARC/pass@8"]),"cell_accuracy":float(x["all"]["accuracy"])})
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@8"],r["cell_accuracy"],r["batch"]))
result={"rows":rows,"selected_batch":winner["batch"],"selection_is_label_informed":True}
(root/"batch_quality_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_BATCH_QUALITY
TRAIN_BATCH="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/batch_quality_selection.json")"
SCREEN_STEPS="$($PY - "$RUN/capacity/ttt_batch${TRAIN_BATCH}/finetune_report.json" "$SCREEN_EXAMPLES" <<'PY_SCREEN_STEPS'
import json, math, sys
x=json.load(open(sys.argv[1]))["adaptation"]
mean=float(x["invocation_effective_examples"])/float(x["invocation_optimizer_steps"])
print(math.ceil(int(sys.argv[2])/mean))
PY_SCREEN_STEPS
)"
# LR/optimizer screen.  Adam-atan2 is the source optimizer, AdamW was stronger
# in some prior post-TTT/RL work, and Muon is explicitly kept below its known
# fast-overfit horizon.  The equal-example endpoint keeps batch comparisons
# interpretable.
ARMS=(
  adamatan_3e5 adamatan_6e5 adamatan_1e4_warm50 adamatan_1e4_const
  adamw_3e5 adamw_1e4 adamw_3e4
  muon_0015 muon_0020 muon_0025
)

reuse_batch32_adamatan6e5() {
  local source_arm="$RUN/screen/batch32_adamatan6e5"
  local target_arm="$RUN/screen/adamatan_6e5"
  local step="$SCREEN_STEPS"
  test -s "$source_arm/checkpoints/step_$step"
  test -s "$source_arm/checkpoints/finetune_report.json"
  test -s "$source_arm/eval_airv8/step_$step/metrics.json"
  if test -s "$target_arm/eval_airv8/step_$step/metrics.json"; then return; fi
  # This optimizer arm is exactly the already completed batch-quality arm:
  # same immutable source, batch 32, 414 steps, Adam-Atan2 6e-5, warmup 50,
  # EMA, augmentation stream, and seed. Reuse it instead of spending another
  # CUDA trajectory. The hard link consumes no duplicate model blocks.
  rm -rf "$target_arm"
  mkdir -p "$target_arm/checkpoints"
  ln "$source_arm/checkpoints/step_$step" "$target_arm/checkpoints/step_$step"
  cp "$source_arm/checkpoints/finetune_report.json" \
    "$source_arm/checkpoints/all_config.yaml" \
    "$source_arm/checkpoints/latest_checkpoint.json" \
    "$target_arm/checkpoints/"
  cp -a "$source_arm/eval_airv8" "$target_arm/eval_airv8"
  "$PY" - "$source_arm" "$target_arm" "$step" <<'PY_REUSE'
import hashlib,json,os,sys
from pathlib import Path
source,target,step=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
source_model=source/"checkpoints"/f"step_{step}"
target_model=target/"checkpoints"/f"step_{step}"
assert source_model.stat().st_ino==target_model.stat().st_ino
payload={"status":"pass","reason":"exact duplicate of batch-quality arm",
 "source_arm":str(source),"target_arm":str(target),"step":step,
 "checkpoint_sha256":hashlib.sha256(source_model.read_bytes()).hexdigest(),
 "same_inode":True,"duplicate_bytes_added":0}
(target/"reuse_manifest.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_REUSE
}

if ! test -f "$RUN/OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE"; then
for arm in "${ARMS[@]}"; do
  case "$arm" in
    adamatan_3e5) opt=adam_atan2; lr=3e-5; mlr=0; warmup=50 ;;
    adamatan_6e5) opt=adam_atan2; lr=6e-5; mlr=0; warmup=50 ;;
    adamatan_1e4_warm50) opt=adam_atan2; lr=1e-4; mlr=0; warmup=50 ;;
    adamatan_1e4_const) opt=adam_atan2; lr=1e-4; mlr=0; warmup=0 ;;
    adamw_3e5) opt=adamw; lr=3e-5; mlr=0; warmup=50 ;;
    adamw_1e4) opt=adamw; lr=1e-4; mlr=0; warmup=50 ;;
    adamw_3e4) opt=adamw; lr=3e-4; mlr=0; warmup=50 ;;
    muon_0015) opt=muon; lr=1e-4; mlr=0.0015; warmup=50 ;;
    muon_0020) opt=muon; lr=1e-4; mlr=0.0020; warmup=50 ;;
    muon_0025) opt=muon; lr=1e-4; mlr=0.0025; warmup=50 ;;
  esac
  # Prior width-1280 work showed Muon can peak and overfit before 2k updates.
  # The exposure-matched screen is already much shorter; retain a hard 1k cap.
  arm_steps="$SCREEN_STEPS"
  test "$opt" != muon || arm_steps=$(( SCREEN_STEPS < 1000 ? SCREEN_STEPS : 1000 ))
  if test "$arm" = adamatan_6e5; then
    reuse_batch32_adamatan6e5
    continue
  fi
  arm_ema_rate="$($PY -c 'import math,sys; print(math.exp(math.log(0.2)/int(sys.argv[1])))' "$arm_steps")"
  train_arm "$arm" "$TRAIN_BATCH" "$arm_steps" "$opt" "$lr" "$mlr" "$warmup" "$arm_ema_rate"
  evaluate_screen "$arm" "$arm_steps" "$RUN/screen/$arm/checkpoints/step_$arm_steps"
done
fi

"$PY" - "$RUN" "$SCREEN_STEPS" "${ARMS[@]}" <<'PY_OPT_SELECTION'
import json, sys
from pathlib import Path
root, step, arms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
rows=[]
for arm in arms:
    arm_step = min(1000, step) if arm.startswith("muon_") else step
    x=json.loads((root/"screen"/arm/"eval_airv8"/f"step_{arm_step}"/"metrics.json").read_text())["metrics"]
    report=json.loads((root/"screen"/arm/"checkpoints"/"finetune_report.json").read_text())
    rows.append({"arm":arm,"step":arm_step,
      "effective_ttt_examples":int(report["adaptation"]["invocation_effective_examples"]),
      "ema_rate":float(report["adaptation"]["ema"]["rate"]),
      "lr_warmup_steps":0 if arm=="adamatan_1e4_const" else 50,
      "pass@1":float(x["ARC/pass@1"]),
      "pass@2":float(x["ARC/pass@2"]),"pass@5":float(x["ARC/pass@5"]),
      "pass@8":float(x["ARC/pass@8"]),"cell_accuracy":float(x["all"]["accuracy"]),
      "shape_accuracy":float(x["all"]["shape_accuracy"])})
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@8"],r["cell_accuracy"]))
result={"rows":rows,"winner":winner,"selection_is_label_informed":True}
(root/"optimizer_lr_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_OPT_SELECTION
WINNER="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["arm"])' "$RUN/optimizer_lr_selection.json")"

# The formal trajectory always restarts from the immutable pretraining source;
# optimizer-screen weights have no downstream consumer after WINNER is fixed.
if ! test -f "$RUN/OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE"; then
  find "$RUN/screen" -type f \
    \( -name 'step_*' -o -name 'training_state_step_*.pt' \) -delete
  touch "$RUN/OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE"
fi

case "$WINNER" in
  adamatan_3e5) OPT=adam_atan2; LR=3e-5; MLR=0; WARMUP=50 ;;
  adamatan_6e5) OPT=adam_atan2; LR=6e-5; MLR=0; WARMUP=50 ;;
  adamatan_1e4_warm50) OPT=adam_atan2; LR=1e-4; MLR=0; WARMUP=50 ;;
  adamatan_1e4_const) OPT=adam_atan2; LR=1e-4; MLR=0; WARMUP=0 ;;
  adamw_3e5) OPT=adamw; LR=3e-5; MLR=0; WARMUP=50 ;;
  adamw_1e4) OPT=adamw; LR=1e-4; MLR=0; WARMUP=50 ;;
  adamw_3e4) OPT=adamw; LR=3e-4; MLR=0; WARMUP=50 ;;
  muon_0015) OPT=muon; LR=1e-4; MLR=0.0015; WARMUP=50 ;;
  muon_0020) OPT=muon; LR=1e-4; MLR=0.0020; WARMUP=50 ;;
  muon_0025) OPT=muon; LR=1e-4; MLR=0.0025; WARMUP=50 ;;
esac

# One uninterrupted winner trajectory drops exposure-normalized checkpoints
# rather than interpreting 25k as optimizer updates on a 50-task suite.
FINAL_CKPT="$RUN/final/$WINNER/checkpoints"
read -r STEP_3K STEP_6K STEP_12K FINAL_STEPS <<<"$($PY - "$RUN/capacity/ttt_batch${TRAIN_BATCH}/finetune_report.json" "$FINAL_EXAMPLES" <<'PY_FINAL_STEPS'
import json,math,sys
x=json.load(open(sys.argv[1]))["adaptation"]
mean=float(x["invocation_effective_examples"])/float(x["invocation_optimizer_steps"])
targets=(3100,6300,12500,int(sys.argv[2]))
steps=[max(1,math.ceil(t/mean)) for t in targets]
assert steps==sorted(set(steps))
print(*steps)
PY_FINAL_STEPS
)"
# Preserve the EMA rule that actually won the matched 12.5k-example screen.
# Retuning decay to the final 25.1k endpoint would make the intermediate
# checkpoints mostly immutable-source weight and, critically, would make the
# 12.5k trajectory checkpoint a different recipe from the selected arm.
FINAL_EMA_RATE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["ema_rate"])' "$RUN/optimizer_lr_selection.json")"
if test ! -s "$FINAL_CKPT/step_$FINAL_STEPS"; then
  mkdir -p "$FINAL_CKPT"
  final_args=(
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG"
    --checkpoint "$SOURCE" --data-path "$DATA0" --output-dir "$FINAL_CKPT"
    --online-steps "$FINAL_STEPS" --log-every 50
    --checkpoint-every 1000 --recovery-keep 12
    --ema-snapshot-steps "$STEP_3K" "$STEP_6K" "$STEP_12K"
    --ema-rate "$FINAL_EMA_RATE"
    --wandb-mode "$WANDB_MODE" --wandb-project arc2026-drm
    --wandb-run-name "w1280_1600k_${WINNER}_trajectory25k_examples"
    global_batch_size="$TRAIN_BATCH" optimizer="$OPT" lr="$LR"
    lr_warmup_steps="$WARMUP" lr_min_ratio=1.0 weight_decay=0.1
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  )
  test "$OPT" != muon || final_args+=(muon_lr="$MLR" muon_momentum=0.95)
  env DISABLE_COMPILE=1 "${final_args[@]}"
fi

"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$FINAL_CKPT/finetune_report.json" \
  --eval-data-root "$DATA8" \
  --output "$RUN/final/$WINNER/cohort_lineage_audit.json" >/dev/null

for step in "$STEP_3K" "$STEP_6K" "$STEP_12K" "$FINAL_STEPS"; do
  out="$RUN/final/$WINNER/eval_airv8"
  metrics="$out/step_$step/metrics.json"
  test -s "$metrics" && continue
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$FINAL_CKPT/step_$step" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA8]" "data_paths_test=[$DATA8]" \
      eval_seed="$EVAL_SEED" "evaluators.0.pass_Ks=[1,2,5,8]" \
      +evaluators.0.save_view_diagnostics=true
done

"$PY" - "$RUN" "$WINNER" "$STEP_3K" "$STEP_6K" "$STEP_12K" "$FINAL_STEPS" <<'PY_STEP_SELECTION'
import json, sys
from pathlib import Path
root, arm = Path(sys.argv[1]), sys.argv[2]; steps=map(int,sys.argv[3:]); rows=[]
for step in steps:
    x=json.loads((root/"final"/arm/"eval_airv8"/f"step_{step}"/"metrics.json").read_text())["metrics"]
    report=json.loads((root/"final"/arm/"checkpoints"/"finetune_report.json").read_text())
    adaptation=report["adaptation"]
    snapshots={int(s["optimizer_step"]):s for s in adaptation["snapshots"]}
    assert step in snapshots
    mean_examples=float(adaptation["invocation_effective_examples"])/float(adaptation["invocation_optimizer_steps"])
    rows.append({"step":step,"pass@1":float(x["ARC/pass@1"]),"pass@2":float(x["ARC/pass@2"]),
      "pass@5":float(x["ARC/pass@5"]),"pass@8":float(x["ARC/pass@8"]),
      "effective_ttt_examples_estimated":round(mean_examples*step),
      "cell_accuracy":float(x["all"]["accuracy"]),"shape_accuracy":float(x["all"]["shape_accuracy"])})
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@8"],r["cell_accuracy"]))
result={"arm":arm,"rows":rows,"winner":winner,"selection_is_label_informed":True,
 "maximum_target_effective_examples":25100}
(root/"ttt_step_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_STEP_SELECTION
BEST_STEP="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["step"])' "$RUN/ttt_step_selection.json")"

# Formal bounded AIRV ladder for the selected checkpoint plus matched source.
# A separate, explicitly justified launcher may later do a full-suite or
# AIRV-128 confirmation; neither is implicit in iterative selection.
for model in source selected; do
  if test "$model" = source; then checkpoint="$SOURCE"; step=1600000; else checkpoint="$FINAL_CKPT/step_$BEST_STEP"; step="$BEST_STEP"; fi
  for airv in 8 32; do
    eval "data=\$DATA$airv"
    out="$RUN/formal/$model/airv$airv"
    metrics="$out/step_$step/metrics.json"
    test -s "$metrics" && continue
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" "data_paths_test=[$data]" \
        eval_seed="$EVAL_SEED" "evaluators.0.pass_Ks=[1,2,5,10,$airv]" \
        +evaluators.0.save_view_diagnostics=true
  done
done

"$PY" - "$RUN" "$WINNER" "$BEST_STEP" "$TRAIN_BATCH" "$EVAL_BATCH" \
  "$OPT" "$LR" "$MLR" "$WARMUP" <<'PY_FINAL'
import json, sys
from pathlib import Path
root, arm = Path(sys.argv[1]), sys.argv[2]
best_step, train_batch, eval_batch = map(int, sys.argv[3:6])
optimizer, lr, muon_lr, warmup = sys.argv[6], float(sys.argv[7]), float(sys.argv[8]), int(sys.argv[9])
rows=[]
for model, step in (("source",1600000),("selected",best_step)):
  for airv in (8,32):
    path=root/"formal"/model/f"airv{airv}"/f"step_{step}"/"metrics.json"
    x=json.loads(path.read_text())["metrics"]
    passes={f"pass@{k}":float(x[f"ARC/pass@{k}"]) for k in (1,2,5)}
    if "ARC/pass@10" in x:
      passes["pass@10"]=float(x["ARC/pass@10"])
    rows.append({"model":model,"airv":airv,"step":step,**passes,
      "pass@max":float(x[f"ARC/pass@{airv}"]),
      "arc15_pass@2":float(x["ARC/arc15_hard20/pass@2"]),
      "arc2_pass@2":float(x["ARC/arc2_holdout30/pass@2"]),
      "cell_accuracy":float(x["all"]["accuracy"]),
      "shape_accuracy":float(x["all"]["shape_accuracy"]),
      "metrics_path":str(path)})
result={"schema_version":1,"status":"complete","selected_arm":arm,
  "selected_ttt_step":best_step,"train_batch":train_batch,"eval_batch":eval_batch,
  "selected_effective_ttt_examples_estimated":int(json.loads((root/"ttt_step_selection.json").read_text())["winner"]["effective_ttt_examples_estimated"]),
  "formal_max_target_effective_examples":25100,
  "optimizer":optimizer,"learning_rate":lr,"muon_learning_rate":muon_lr,
  "lr_warmup_steps":warmup,
  "selection_is_label_informed":True,"rows":rows}
(root/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_FINAL

# Screen weights and optimizer recovery states are disposable only after every
# selection and bounded metric row is fixed. Preserve the source pretraining
# lineage, selected TTT checkpoint, final exposure-bounded endpoint, and reports.
if ! test -f "$RUN/POST_SWEEP_CHECKPOINT_CLEANUP_COMPLETE"; then
  find "$RUN/screen" -type f \
    \( -name 'step_*' -o -name 'training_state_step_*.pt' \) -delete
  while IFS= read -r -d '' checkpoint; do
    name="$(basename "$checkpoint")"
    if test "$name" != "step_$BEST_STEP" && test "$name" != "step_$FINAL_STEPS"; then
      rm -f "$checkpoint"
    fi
  done < <(find "$FINAL_CKPT" -maxdepth 1 -type f -name 'step_*' -print0)
  find "$FINAL_CKPT" -maxdepth 1 -type f -name 'training_state_step_*.pt' -delete
  test -s "$FINAL_CKPT/step_$BEST_STEP"
  test -s "$FINAL_CKPT/step_$FINAL_STEPS"
  test -s "$SOURCE"
  touch "$RUN/POST_SWEEP_CHECKPOINT_CLEANUP_COMPLETE"
fi

rm -f "$RUN/BLOCKED"
touch "$RUN/W1280_STEP1600K_DEV50_ONLINE_LOO_SWEEP_COMPLETE"
echo "[$(date -Is)] width-1280 step-1.6M dev50 online-LOO sweep complete"
