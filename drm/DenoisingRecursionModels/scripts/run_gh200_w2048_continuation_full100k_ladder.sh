#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_continuation_full100k_ladder_20260813}"
SOURCE_ROOT="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
ORDINARY_ROOT="$BASE/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812"
CONJOINT_ROOT="$BASE/checkpoints/drm_w2048_conjoint_continuation_1650k_to1700k_20260812"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL8="$BASE/data/arc15_hard100_arc2_full120_aug8_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
TTT_BATCH=16
TTT_STEPS=6250
TTT_LR=3e-5
TTT_WARMUP=400
EMA_RATE=0.99
TTT_SEED=0
EVAL_SEED=20260808
EVAL_BATCH=192
SNAPSHOT_STEPS=(1563 3125 4688 6250)
NEW_ARMS=(source_1600 ordinary_1650 conjoint_1650 ordinary_1675 conjoint_1675 ordinary_1700 conjoint_1700)
WANDB_GROUP=drm_w2048_continuation_full100k_online_ladder_20260813
WANDB_RUN_REVISION=corrected_online_v2

declare -A CHECKPOINTS=(
  [source_1600]="$SOURCE_ROOT/step_1600000"
  [ordinary_1650]="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/matched_control/step_1650000"
  [conjoint_1650]="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite/step_1650000"
  [ordinary_1675]="$ORDINARY_ROOT/step_1675000"
  [ordinary_1700]="$ORDINARY_ROOT/step_1700000"
  [conjoint_1675]="$CONJOINT_ROOT/step_1675000"
  [conjoint_1700]="$CONJOINT_ROOT/step_1700000"
)
declare -A SHAS=(
  [source_1600]=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
  [ordinary_1650]=d58ef9d5dfb246958acb6fc7a43730f94d6e31772b29b015cdbfbfe41c946da9
  [conjoint_1650]=d570137509681c32a8b3a61088903585c47f36cd3cf2745c9d23f25a4e723780
  [ordinary_1675]=4ccbc15e5ccfc40560e597d4eb3c4b857fe5b83e855ec960c791a929051a0038
  [ordinary_1700]=d076750b978a172f78c6db43ab216155f74e3b2d7bb33edc2dc053ee097988e3
  [conjoint_1675]=71da0abddfeb933e3e80e6691cfeb5da96dcb9735796505d8f2a5a2f4261a403
  [conjoint_1700]=226b531d321f5f6c6adefe0e303e89c93a86a59c9db37f5f3f801f31adba2b20
)

mkdir -p "$RUN"/{ttt,evals,analysis,wandb,torchinductor_cache}
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another full100k ladder owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
rm -f "$RUN/BLOCKED"
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for tag in "${!CHECKPOINTS[@]}"; do
  test -s "${CHECKPOINTS[$tag]}"
  echo "${SHAS[$tag]}  ${CHECKPOINTS[$tag]}" | sha256sum -c -
done
for root in "$TRAIN_DATA" "$EVAL8" "$EVAL32"; do
  test -s "$root/eval_suite_manifest.json"
done

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_continuation_full100k_ladder.sh
  "$PY" -m py_compile finetune_checkpoint.py evaluate_checkpoint.py \
    scripts/audit_ttt_data_separation.py \
    scripts/audit_finetune_input_denoising_endpoint.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_puzzle_augmentation.py tests/test_input_denoising_adapter.py \
    tests/test_audit_ttt_data_separation.py \
    tests/test_w2048_continuation_full100k_ladder_launcher.py
  "$PY" - "$TRAIN_DATA" "$EVAL8" "$EVAL32" "$RUN/protocol_audit.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
import numpy as np
train,eval8,eval32,out=map(Path,sys.argv[1:])
expected={"arc15_hard100":{"tasks":100,"support_pairs":400,"query_outputs":100},
          "arc2_full120":{"tasks":120,"support_pairs":358,"query_outputs":172}}
for root,views in ((train,0),(eval8,8),(eval32,32)):
    manifest=json.loads((root/"eval_suite_manifest.json").read_text())
    assert manifest["num_aug"]==views and manifest["seed"]==20260808
    assert manifest["task_groups"]==expected
assert np.load(train/"train/all__inputs.npy",mmap_mode="r").shape==(758,900)
assert np.load(train/"test/all__inputs.npy",mmap_mode="r").shape==(272,900)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()
payload={"status":"pass","ttt_seed":0,"eval_seed":20260808,
 "ttt_examples":100000,"ttt_steps":6250,"ttt_batch":16,
 "optimizer":"adam_atan2","lr":3e-5,"warmup_steps":400,"ema_rate":0.99,
 "snapshot_steps":[1563,3125,4688,6250],
 "snapshot_examples":[25008,50000,75008,100000],
 "common_dynamic_online_stream":True,
 "support_complete_puzzles":True,
 "leave_one_support_pair_out":True,
 "query_labels_loaded_by_ttt":False,
 "manifests":{str(p):sha(p) for p in
   (train/"eval_suite_manifest.json",eval8/"eval_suite_manifest.json",
    eval32/"eval_suite_manifest.json")}}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source finetune_checkpoint.py --data-root "$TRAIN_DATA" \
    --output "$RUN/ttt_data_separation_audit.json"
  "$PY" - "$RUN/ttt_data_separation_audit.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="pass" and x["train_rows"]==758
assert x["test_query_rows"]==272 and x["query_labels_loaded_by_adaptation"] is False
PY
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

config_for() {
  [[ "$1" == conjoint_* ]] && echo "$CONJOINT_CONFIG" || echo "$BASE_CONFIG"
}

train_arm() {
  local tag="$1" config out adapted
  config="$(config_for "$tag")"
  out="$RUN/ttt/$tag"
  adapted="$out/step_$TTT_STEPS"
  mkdir -p "$out"
  if ! test -s "$adapted"; then
    local -a overrides=()
    if [[ "$tag" == conjoint_* ]]; then
      overrides+=(arch.input_denoising_anneal_start_fraction=0.5)
      overrides+=(arch.input_denoising_anneal_end_fraction=0.9)
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
      WANDB_RUN_GROUP="$WANDB_GROUP" \
      "$PY" -u finetune_checkpoint.py --config-name "$config" \
        --checkpoint "${CHECKPOINTS[$tag]}" --data-path "$TRAIN_DATA" \
        --output-dir "$out" --online-steps "$TTT_STEPS" \
        --max-steps "$TTT_STEPS" --resume --log-every 25 \
        --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps 1563 3125 4688 6250 --ema-rate "$EMA_RATE" \
        --wandb-mode online --wandb-project arc2026-drm-conjoint-denoising-ttt \
        --wandb-run-name "drm_w2048_full100k_online_${tag}_20260813_${WANDB_RUN_REVISION}" \
        --wandb-run-id "drm-w2048-full100k-online-${tag}-20260813-${WANDB_RUN_REVISION}" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
        lr="$TTT_LR" lr_min_ratio=1.0 lr_warmup_steps="$TTT_WARMUP" \
        seed="$TTT_SEED" augment_train=true augment_dihedral=true \
        augment_color=true augment_translate=true "${overrides[@]}"
  fi
  "$PY" - "$out/finetune_report.json" "${CHECKPOINTS[$tag]}" "$tag" <<'PY'
import json,sys
from pathlib import Path
x=json.load(open(sys.argv[1])); a=x["adaptation"]; c=a["config"]
assert str(x["source"]["checkpoint"])==sys.argv[2]
assert a["optimizer_steps"]==6250 and a["dataloader_batches_consumed"]==6250
assert a["online_train_steps"]==6250 and a["support_complete_puzzles"] is True
assert c["global_batch_size"]==16 and c["optimizer"]=="adam_atan2"
assert c["lr"]==3e-5 and c["lr_warmup_steps"]==400 and c["seed"]==0
assert a["ema"]["enabled"] and a["ema"]["rate"]==0.99
assert c["online_train_steps"]==6250 and c["support_complete_puzzles"] is True
for key in ("augment_train","augment_dihedral","augment_color","augment_translate"):
    assert c[key] is True
steps={int(s["optimizer_step"]) for s in a["snapshots"]}
assert {1563,3125,4688,6250}.issubset(steps),steps
for step in (1563,3125,4688,6250):
    assert Path(sys.argv[1]).parent.joinpath(f"step_{step}").is_file()
if sys.argv[3].startswith("conjoint_"):
    assert c["arch"]["input_denoising"] is True
    assert c["arch"]["input_denoising_anneal_start_fraction"]==0.5
    assert c["arch"]["input_denoising_anneal_end_fraction"]==0.9
PY
  if [[ "$tag" == conjoint_* ]]; then
    "$PY" scripts/audit_finetune_input_denoising_endpoint.py \
      --report "$out/finetune_report.json" \
      --output "$out/input_denoising_endpoint_audit.json" \
      --expected-step "$TTT_STEPS"
  fi
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$step" "$views" <<'PY'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); m=x["metrics"]
assert x["checkpoint"]==sys.argv[2] and x["step"]==int(sys.argv[3])
views=int(sys.argv[4]); ks=(1,2,5,views) if views==8 else (1,2,5,10,32)
for group in ("ARC","ARC/arc15_hard100","ARC/arc2_full120"):
    for k in ks: assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")))["queries"]
assert len(q)==272
assert Counter(r["task_group"] for r in q)=={"arc15_hard100":100,"arc2_full120":172}
PY
}

evaluate_one() {
  local tag="$1" step="$2" views="$3" config checkpoint data out metrics
  config="$(config_for "$tag")"
  checkpoint="$RUN/ttt/$tag/step_$step"
  data="$EVAL8"; [[ "$views" == 32 ]] && data="$EVAL32"
  out="$RUN/evals/$tag/airv$views"
  metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then
    local pass_ks="[1,2,5,8]"
    [[ "$views" == 32 ]] && pass_ks="[1,2,5,10,32]"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=$pass_ks" \
        +evaluators.0.save_view_diagnostics=true
  fi
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

for tag in "${NEW_ARMS[@]}"; do
  train_arm "$tag"
  for step in "${SNAPSHOT_STEPS[@]}"; do
    evaluate_one "$tag" "$step" 8
  done
  evaluate_one "$tag" "$TTT_STEPS" 32
done

"$PY" - "$RUN" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def exposure_by_step(tag):
    report=json.load(open(root/f"ttt/{tag}/finetune_report.json"))
    return dict((int(snapshot["optimizer_step"]),int(snapshot["invocation_effective_examples"])) for snapshot in report["adaptation"]["snapshots"])
def metrics_row(tag,step,views,path):
    x=json.load(open(path)); m=x["metrics"]
    q=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    ks=(1,2,5,8) if views==8 else (1,2,5,10,32)
    return {"tag":tag,"ttt_step":step,
      "nominal_ttt_examples":step*16,
      "effective_ttt_examples":exposure_by_step(tag)[step],
      "airv":views,
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in ks},
      "arc15_hard100":{f"pass@{k}":float(m[f"ARC/arc15_hard100/pass@{k}"]) for k in ks},
      "arc2_full120":{f"pass@{k}":float(m[f"ARC/arc2_full120/pass@{k}"]) for k in ks},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "covered_queries":sum(r.get("correct_rank") is not None for r in q)}
rows=[]
for tag in ("source_1600","ordinary_1650","conjoint_1650","ordinary_1675","conjoint_1675","ordinary_1700","conjoint_1700"):
    for step in (1563,3125,4688,6250):
        rows.append(metrics_row(tag,step,8,root/f"evals/{tag}/airv8/step_{step}/metrics.json"))
    rows.append(metrics_row(tag,6250,32,root/f"evals/{tag}/airv32/step_6250/metrics.json"))
terminal={r["tag"]:r for r in rows if r["ttt_step"]==6250 and r["airv"]==32}
ordinary=terminal["ordinary_1700"]; conjoint=terminal["conjoint_1700"]
deltas={
 "combined_pass2":conjoint["combined"]["pass@2"]-ordinary["combined"]["pass@2"],
 "combined_pass32":conjoint["combined"]["pass@32"]-ordinary["combined"]["pass@32"],
 "arc2_pass2":conjoint["arc2_full120"]["pass@2"]-ordinary["arc2_full120"]["pass@2"],
 "arc2_pass32":conjoint["arc2_full120"]["pass@32"]-ordinary["arc2_full120"]["pass@32"],
 "cell_accuracy":conjoint["cell_accuracy"]-ordinary["cell_accuracy"]}
payload={"status":"complete","scope":"historical full-suite 100k-example TTT replication",
 "protocol":{"ttt_seed":0,"eval_seed":20260808,"batch":16,"steps":6250,
  "nominal_examples":100000,
  "effective_examples_note":"Actual non-padding exposure is recorded per row because complete-puzzle packing leaves padding slots.",
  "optimizer":"adam_atan2","lr":3e-5,"warmup":400,"ema":0.99,"online_train_steps":6250,"support_complete_puzzles":True},
 "rows":rows,"terminal_rows":terminal,"conjoint_1700_minus_ordinary_1700":deltas,
 "decision_pending_review":True,
 "artifact_sha256_manifest":"analysis/terminal_artifact_checksums.sha256"}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps({"terminal_rows":terminal,"deltas":deltas},indent=2,sort_keys=True))
PY

find "$RUN/evals" -type f \( -name metrics.json -o -name candidate_diagnostics.json -o -name view_diagnostics.json \) -print0 | sort -z | xargs -0 sha256sum > "$RUN/analysis/terminal_artifact_checksums.sha256"
sha256sum "$RUN/summary.json" >> "$RUN/analysis/terminal_artifact_checksums.sha256"

rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 continuation full100k TTT ladder complete"
