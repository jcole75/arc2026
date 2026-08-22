#!/usr/bin/env bash
set -Eeuo pipefail

# Zero-update, query-label-free prerequisite for PIPO-style update
# verification.  It evaluates one fixed leave-one-support-pair-out trajectory
# across the corrected full-suite content-credit checkpoints.  This launcher
# does not perform TTT or RL and does not authorize closed-loop training.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_pipo_support_audit_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_pipo_support_trajectory_audit_20260811}"
DATA="${DRM_DATA:-$BASE/data/adaptive_support_leave_one_out_full220_aug0_seed20260811}"
MANIFEST="$DATA/support_leave_one_out_probe_manifest.json"
CONFIG="${DRM_CONFIG:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval}"
SOURCE="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_SHA256=9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9
ARM_ROOT="$BASE/runs/drm_w2048_decoded_geometry_content_control_20260811/arm"
EVAL_SEED="${DRM_EVAL_SEED:-20260811}"
HEADROOM_GIB="${DRM_HEADROOM_GIB:-86.0}"
WAIT_MARKER="${DRM_WAIT_MARKER:-}"

declare -A ARM_SHA256=(
  [25]=e6aa48fd8e16df153905ecb5a35a397f041e5f5812cbeef41cac4259e2f2bb41
  [50]=46d03c26d11fded48e0ce011c587fe62dbb75d880789e9a35bc254077a1ca929
  [75]=6e9f5672255dc3f3e8b7aa7c9ad6edb7b0b967789d96e3df289948b7e40e26cd
  [100]=5e64cb8c97ecd4d092ea64be4a32cd6250157be379ddd893e866324b29a6001d
  [125]=27b4f230f59870aec3086367ba223e73a025da5652ceb296736ba6d1a0909fb9
)

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another PIPO support audit owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

test -x "$PY"
test -s "$ROOT/evaluate_checkpoint.py"
test -s "$ROOT/scripts/analyze_pipo_support_trajectory.py"
test -s "$MANIFEST"
test -s "$DATA/test/all__inputs.npy"
echo "$SOURCE_SHA256  $SOURCE" | sha256sum -c -
for step in 25 50 75 100 125; do
  echo "${ARM_SHA256[$step]}  $ARM_ROOT/step_$step" | sha256sum -c -
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$RUN/capacity" "$RUN/evals"

"$PY" - "$MANIFEST" "$ARM_ROOT/rl_run.json" "$RUN/preflight.json" <<'PY_PREFLIGHT'
import hashlib, json, sys
from pathlib import Path
manifest_path, run_path, output = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
assert manifest["contains_query_labels"] is False
assert manifest["contains_support_labels"] is True
assert manifest["held_pair_excluded_from_context"] is True
assert manifest["additional_ttt_permitted"] is False
assert manifest["source_task_count"] == 220
assert manifest["pseudo_task_count"] == 758
assert manifest["support_output_count"] == 758
assert manifest["task_groups"] == {
    "arc15_hard100": {"source_tasks": 100, "pseudo_tasks": 400, "support_outputs": 400},
    "arc2_full120": {"source_tasks": 120, "pseudo_tasks": 358, "support_outputs": 358},
}
run = json.loads(run_path.read_text())
assert run["data_path"].endswith("arc15_hard100_arc2_full120_aug0_seed20260808")
assert run["optimizer"] == "adamw" and float(run["learning_rate"]) == 1e-6
assert int(run["checkpoint_interval"]) == 25 and int(run["steps"]) == 125
result = {
    "status": "pass",
    "purpose": "zero-update PIPO support trajectory audit",
    "contains_query_labels": False,
    "optimizer_updates": 0,
    "manifest": str(manifest_path),
    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "source_rl_run": str(run_path),
    "source_rl_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
}
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
PY_PREFLIGHT

if test -n "$WAIT_MARKER"; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
    sleep 60
  done
fi
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present; waiting"
  sleep 30
done

# Capacity-only, equal-768-view inference screen. ARC evaluators are disabled,
# so support labels do not select the batch.
for batch in 128 192 256; do
  batches=$((768 / batch))
  out="$RUN/capacity/batch$batch"
  metrics="$out/step_6250/metrics.json"
  test -s "$metrics" && continue
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --output-dir "$out" --step 6250 \
      global_batch_size="$batch" "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
      eval_seed="$EVAL_SEED" max_eval_batches="$batches" evaluators=[]
done

"$PY" - "$RUN" "$HEADROOM_GIB" <<'PY_BATCH'
import json, math, sys
from pathlib import Path
root, limit = Path(sys.argv[1]), float(sys.argv[2])
rows=[]
for batch in (128,192,256):
    path=root/"capacity"/f"batch{batch}"/"step_6250"/"metrics.json"
    x=json.loads(path.read_text()); benchmark=x["benchmark"]
    seconds=float(benchmark["evaluation_seconds"])
    peak=benchmark.get("cuda_peak_reserved_gib")
    if peak is None or not math.isfinite(float(peak)) or seconds <= 0:
        raise ValueError(f"invalid capacity metrics for batch {batch}")
    rows.append({"batch":batch,"examples_per_second":768/seconds,
                 "peak_reserved_gib":float(peak)})
safe=[row for row in rows if row["peak_reserved_gib"] <= limit]
if not safe: raise RuntimeError(f"no safe PIPO inference batch: {rows}")
winner=max(safe,key=lambda row:(row["examples_per_second"],row["batch"]))
result={"rows":rows,"headroom_limit_gib":limit,"compute_matched_views":768,
        "selected_batch":winner["batch"],"selection_uses_labels":False}
(root/"batch_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_BATCH
EVAL_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/batch_selection.json")"

evaluate_arm() {
  local name="$1" model_step="$2" checkpoint="$3"
  local out="$RUN/evals/$name"
  local metrics="$out/step_$model_step/metrics.json"
  test -s "$metrics" && return
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$model_step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
      eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1]" +evaluators.0.save_view_diagnostics=true
}

evaluate_arm source 6250 "$SOURCE"
for step in 25 50 75 100 125; do
  evaluate_arm "step$step" "$step" "$ARM_ROOT/step_$step"
done

"$PY" - "$RUN" "$MANIFEST" <<'PY_PROTOCOL'
import json, sys
from pathlib import Path
root, manifest = map(Path, sys.argv[1:])
arms=[]
for name, trajectory_step, model_step in [
    ("source",0,6250),("step25",25,25),("step50",50,50),
    ("step75",75,75),("step100",100,100),("step125",125,125),
]:
    base=root/"evals"/name/f"step_{model_step}"
    metrics=base/"metrics.json"
    candidates=base/"evaluators"/"ARC"/"candidate_diagnostics.json"
    if not metrics.is_file() or not candidates.is_file():
        raise FileNotFoundError(f"incomplete PIPO arm {name}")
    arms.append({"name":name,"trajectory_step":trajectory_step,
                 "metrics_path":str(metrics),"candidates_path":str(candidates)})
protocol={"schema_version":1,"split_seed":826401,"manifest":str(manifest),
          "inference_budget":"AIRV-1 deterministic support pseudoqueries",
          "arms":arms}
(root/"protocol.json").write_text(json.dumps(protocol,indent=2,sort_keys=True)+"\n")
print(json.dumps(protocol,indent=2,sort_keys=True))
PY_PROTOCOL

"$PY" scripts/analyze_pipo_support_trajectory.py \
  --protocol "$RUN/protocol.json" --manifest "$MANIFEST" \
  --output "$RUN/summary.json"

rm -f "$RUN/BLOCKED"
touch "$RUN/PIPO_SUPPORT_TRAJECTORY_AUDIT_COMPLETE"
echo "[$(date -Is)] PIPO support trajectory audit complete"
