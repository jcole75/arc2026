#!/usr/bin/env bash
set -Eeuo pipefail

# Candidate-specific LR selection after the long-prompt batch frontier.  Every
# arm receives the same estimated GH200 process-wall budget and is selected on
# the task-disjoint 64-task Forge probe.  Scratch checkpoints are removed only
# after their metrics are durable.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_compute_match_20260816}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PILOTS="${DRM_PILOT_RUN:-$BASE/runs/drm_w1280_codet5_compute_match_batch_pilots_20260816}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_codet5_compute_match_lr_screen_20260816}"
FULL_LARGE_SOURCE="$BASE/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816/source_codet5_large_edit/step_1600000"
LARGE_MODEL="$BASE/models/codet5_large_20260815"
SMALL_MODEL="$BASE/models/codet5_small_exact_kaggle_input_20260816"
XFORMERS="$BASE/deps/xformers_0_0_30_torch270_cu128_20260816"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
FORGE="$BASE/data/drm_pool_concept_forge_train_safe_seed20260815"
PROBE_SPLIT="$BASE/data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816"
FORGE_LR_TUNE="$PROBE_SPLIT/lr_tune32"
START_STEP=1600000
WALL_BUDGET="${DRM_LR_SCREEN_WALL_SECONDS:-300}"
read -r -a PEAKS <<<"${DRM_LR_PEAKS:-1.0e-5 2.0e-5 4.0e-5}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

while [[ ! -s "$PILOTS/BATCH_CONFIRMED" ]]; do
  [[ ! -s "$PILOTS/FAILED" ]] || { echo "batch pilots failed: $PILOTS" >&2; exit 1; }
  sleep 30
done

"$PY" - "$PROBE_SPLIT/split_manifest.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["task_overlap"] == 0
assert payload["lr_tune"]["count"] == 32
assert payload["final_holdout"]["count"] == 32
PY

cd "$ROOT"
export PYTHONPATH="$XFORMERS:$ROOT"
export PYTHONUNBUFFERED=1 DISABLE_COMPILE=1 USE_TF=0 TRANSFORMERS_NO_TF=1
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$BASE/cache/huggingface"
export DRM_CODET5_LARGE_MODEL_PATH="$LARGE_MODEL"
export DRM_CODET5_MODEL_PATH="$SMALL_MODEL"

candidates=(
  large_full_edit large_fast2_edit large_fast3_edit large_fast4_edit
  small_edit_4096 small_edit_2100 small_edit_1536 small_edit_1024 small_noedit_2100
)

model_for() {
  case "$1" in large_*) echo "$LARGE_MODEL" ;; small_*) echo "$SMALL_MODEL" ;; esac
}
config_for() {
  case "$1" in
    large_full_edit) echo cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_forge_continuation ;;
    large_fast2_edit) echo cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast2_compute_match ;;
    large_fast3_edit) echo cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast3_compute_match ;;
    large_fast4_edit) echo cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast4_compute_match ;;
    small_edit_*) echo cfg_pretrain_support_idfree_w1280_c4_edit_codet5_small_compute_match ;;
    small_noedit_*) echo cfg_pretrain_support_idfree_w1280_c4_codet5_small_compute_match ;;
  esac
}
eval_config_for() {
  case "$1" in
    large_full_edit) echo cfg_eval_support_w1280_edit_codet5_large_forge_probe ;;
    large_fast*) echo cfg_eval_support_w1280_edit_codet5_large_shallow_forge_probe ;;
    small_edit_*) echo cfg_eval_support_w1280_edit_codet5_small_forge_probe ;;
    small_noedit_*) echo cfg_eval_support_w1280_codet5_small_forge_probe ;;
  esac
}
layers_for() {
  case "$1" in large_fast2_edit) echo 2 ;; large_fast3_edit) echo 3 ;; large_fast4_edit) echo 4 ;; *) echo 0 ;; esac
}
max_length_for() {
  case "$1" in large_fast*) echo 2100 ;; small_*_1024) echo 1024 ;; small_*_1536) echo 1536 ;; small_*_2100) echo 2100 ;; *) echo 4096 ;; esac
}
source_for() {
  case "$1" in
    large_full_edit) echo "$FULL_LARGE_SOURCE" ;;
    small_edit_*) echo "$PILOTS/sources/small_edit/step_$START_STEP" ;;
    small_noedit_*) echo "$PILOTS/sources/small_noedit/step_$START_STEP" ;;
    large_fast*) echo "$PILOTS/sources/$1/step_$START_STEP" ;;
  esac
}

selected_field() {
  "$PY" - "$PILOTS/summary.json" "$1" "$2" <<'PY'
import json, sys
p=json.load(open(sys.argv[1], encoding="utf-8"))
print(p["selected"][sys.argv[2]][sys.argv[3]])
PY
}

steps_for_budget() {
  "$PY" - "$PILOTS/summary.json" "$1" "$WALL_BUDGET" <<'PY'
import json, math, sys
p=json.load(open(sys.argv[1], encoding="utf-8"))["selected"][sys.argv[2]]
budget=float(sys.argv[3])
setup=max(float(p["pilot_wall_seconds"])-float(p["pilot_training_seconds"]), 0.0)
usable=max(budget-setup, float(p["pilot_training_seconds"]))
steps=max(12, math.floor(usable * float(p["training_examples_per_second"]) / int(p["batch"])))
print(steps)
PY
}

ratio_for_peak() {
  "$PY" - "$1" <<'PY'
import sys
print(6.0e-6 / float(sys.argv[1]))
PY
}

cleanup_checkpoint() {
  "$PY" - "$RUN" "$1" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve(); path=Path(sys.argv[2]).resolve()
if root not in path.parents or path.name.startswith("step_") is False:
    raise SystemExit(f"refusing unexpected checkpoint cleanup: {path}")
if path.is_file(): path.unlink()
latest=path.parent / "latest_checkpoint.json"
if latest.is_file(): latest.unlink()
PY
}

run_lr_arm() {
  local name="$1" peak="$2" peak_tag="$3"
  local batch microbatch steps endpoint warmup ratio model config eval_config layers max_length source arm checkpoints results log status
  batch="$(selected_field "$name" batch)"
  microbatch="$(selected_field "$name" encoder_microbatch)"
  steps="$(steps_for_budget "$name")"
  endpoint=$((START_STEP + steps))
  warmup=$((steps / 4)); (( warmup >= 1 )) || warmup=1
  ratio="$(ratio_for_peak "$peak")"
  model="$(model_for "$name")"; config="$(config_for "$name")"; eval_config="$(eval_config_for "$name")"
  layers="$(layers_for "$name")"; max_length="$(max_length_for "$name")"; source="$(source_for "$name")"
  arm="$RUN/arms/$name/lr_$peak_tag"; checkpoints="$arm/checkpoints"; results="$arm/results"; log="$arm/train.log"
  mkdir -p "$arm" "$checkpoints" "$results"
  [[ -s "$source" ]] || { echo "missing candidate source: $source" >&2; return 1; }
  if [[ ! -s "$arm/train_report.json" ]]; then
    set +e
    /usr/bin/time -f '[wall] seconds=%e max_rss_kb=%M' \
      "$PY" -m torch.distributed.run --nproc-per-node 1 \
        --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
        pretrain.py --config-name "$config" \
        "data_paths=[$NVARC,$MEGA,$ARCGEN,$FORGE]" \
        'data_sampling_weights=[0.72,0.135,0.045,0.10]' \
        data_sampling_weight_unit=example data_seed_offset=0 epochs=10 \
        global_batch_size="$batch" max_steps="$endpoint" stop_after_steps="$endpoint" \
        load_checkpoint="$source" resume_checkpoint_state=true \
        resume_optimizer_allow_appended_params=false save_optimizer_state=true \
        checkpoint_path="$checkpoints" checkpoint_interval_steps=null checkpoint_keep=1 \
        "arch.support_codet5_model_path=$model" arch.support_codet5_max_length="$max_length" \
        arch.support_codet5_truncation_side=left arch.support_codet5_sort_by_length=true \
        arch.support_codet5_attention_backend=xformers \
        arch.support_codet5_encoder_layer_limit="$layers" \
        arch.support_codet5_encoder_microbatch_size="$microbatch" \
        lr="$peak" lr_min_ratio="$ratio" lr_warmup_steps="$warmup" \
        lr_schedule_offset_step="$START_STEP" lr_warmup_start_ratio="$ratio" \
        weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 \
        run_name="compute-match-lr-$name-$peak_tag" project_name=arc2026-drm-codet5-compute-match \
        seed=42 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}; set -e
    "$PY" - "$log" "$arm/train_report.json" "$name" "$peak" "$batch" "$microbatch" "$steps" "$status" "$WALL_BUDGET" <<'PY'
import json, os, re, sys
from pathlib import Path
log, out = map(Path, sys.argv[1:3])
name, peak, batch, microbatch, steps, status, budget = sys.argv[3:]
t=log.read_text(encoding="utf-8",errors="replace")
c=re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]","",t).replace("\r","\n")
wall=re.findall(r"\[wall\] seconds=([0-9.]+)",c)
elapsed=re.findall(r"\[(?:(\d+):)?(\d+):(\d+)<00:00",c)
train=None
if elapsed:
 h,m,s=elapsed[-1]; train=int(h or 0)*3600+int(m)*60+int(s)
p={"candidate":name,"peak_lr":float(peak),"batch":int(batch),"encoder_microbatch":int(microbatch),"steps":int(steps),"examples":int(batch)*int(steps),"exit_status":int(status),"target_wall_seconds":float(budget),"wall_seconds":float(wall[-1]) if wall else None,"training_seconds":train}
tmp=out.with_name(f"{out.name}.tmp-{os.getpid()}"); tmp.write_text(json.dumps(p,indent=2,sort_keys=True)+"\n"); os.replace(tmp,out)
PY
    (( status == 0 )) || return "$status"
  fi
  local checkpoint="$checkpoints/step_$endpoint"
  local metrics="$results/step_$endpoint/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    "$PY" -u evaluate_checkpoint.py --config-name "$eval_config" \
      --checkpoint "$checkpoint" --output-dir "$results" --step "$endpoint" \
      "arch.support_codet5_model_path=$model" arch.support_codet5_max_length="$max_length" \
      arch.support_codet5_truncation_side=left arch.support_codet5_sort_by_length=true \
      arch.support_codet5_attention_backend=xformers \
      arch.support_codet5_encoder_layer_limit="$layers" \
      arch.support_codet5_encoder_microbatch_size="$microbatch" \
      global_batch_size=128 "data_paths=[$FORGE_LR_TUNE]" "data_paths_test=[$FORGE_LR_TUNE]" \
      eval_seed=20260816
  fi
  cleanup_checkpoint "$checkpoint"
}

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
for name in "${candidates[@]}"; do
  index=0
  for peak in "${PEAKS[@]}"; do
    run_lr_arm "$name" "$peak" "$index"
    index=$((index + 1))
  done
done

"$PY" - "$RUN" "$WALL_BUDGET" "${candidates[@]}" <<'PY'
import json, os, sys
from pathlib import Path
root=Path(sys.argv[1]); budget=float(sys.argv[2]); candidates=sys.argv[3:]
selected={}; rows=[]
for name in candidates:
    family=[]
    for arm in sorted((root/"arms"/name).glob("lr_*")):
        report=json.loads((arm/"train_report.json").read_text())
        result_dirs=sorted((arm/"results").glob("step_*"))
        if len(result_dirs)!=1: raise SystemExit(f"missing result for {arm}")
        metrics_path=result_dirs[0]/"metrics.json"; metrics=json.loads(metrics_path.read_text())["metrics"]
        row={**report,"pass_at_1":metrics["ARC/forge_probe/pass@1"],"pass_at_2":metrics["ARC/forge_probe/pass@2"],"pass_at_5":metrics["ARC/forge_probe/pass@5"],"pass_at_10":metrics["ARC/forge_probe/pass@10"],"pass_at_32":metrics["ARC/forge_probe/pass@32"],"cell_accuracy":metrics["all"]["accuracy"],"lm_loss":metrics["all"]["lm_loss"],"metrics_path":str(metrics_path),"checkpoint_removed_after_evaluation":True}
        rows.append(row); family.append(row)
    def rank(r): return (r["pass_at_2"],r["pass_at_10"],r["pass_at_1"],r["cell_accuracy"],-r["lm_loss"])
    best=max(family,key=rank)
    selected[name]={"peak_lr":best["peak_lr"],"rank":list(rank(best)),"metrics_path":best["metrics_path"]}
payload={"format_version":1,"status":"complete","task_disjoint_probe":True,"query_labels_used_for_training":False,"lr_selection_task_count":32,"lr_selection_dataset":"forge_probe_compute_match_split_20260816/lr_tune32","final_holdout_task_overlap":0,"target_process_wall_seconds_per_lr":budget,"selection_rank":["pass@2","pass@10","pass@1","cell_accuracy","negative_lm_loss"],"rows":rows,"selected":selected,"scratch_checkpoints_removed":True}
out=root/"summary.json"; tmp=out.with_name(f"{out.name}.tmp-{os.getpid()}"); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); os.replace(tmp,out); print(json.dumps(payload,indent=2,sort_keys=True))
PY

printf '%s summary=%s\n' "$(date --iso-8601=seconds)" "$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[compute-match-lr] complete summary=$RUN/summary.json"
