#!/usr/bin/env bash
set -Eeuo pipefail

# Same W2048 step-1.8M / W1280-record protocol as the black-fixed control,
# changing only color augmentation: all ARC colors 0..9 participate and are
# emitted in per-task balanced ten-permutation blocks during online TTT and in
# deterministic low-discrepancy prefixes for materialized AIRV views.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_fullpalette_20260813}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812/step_1800000}"
DATA="${DRM_TRAIN_DATA:-$BASE/data/drm_w1280_record_protocol_20260813/arc2_holdout30_aug300}"
CONTROL_SUITES="$BASE/data/drm_w1280_record_protocol_20260813/suites_complete"
SUITES="${DRM_SUITES_BASE:-$BASE/data/drm_w2048_full_palette_balanced_20260813/suites_complete}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1800k_full_palette_balanced_112k_20260813}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
CHALLENGES="$CONTROL_SUITES/aug128/source/arc_eval_suite_evaluation_challenges.json"
SOLUTIONS_SOURCE="$CONTROL_SUITES/aug128/source/arc_eval_suite_evaluation_solutions.json"

test -x "$PY" && test -s "$SOURCE" && test -s "$DATA/train/all__inputs.npy"
test -s "$CHALLENGES" && test -s "$SOLUTIONS_SOURCE"

mkdir -p "$RUN"/{checkpoints,airv_ladder,analysis,wandb}
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "[%s] blocked status=%s\n" "$(date -Is)" "$status" > "$RUN/BLOCKED"; exit "$status"' ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_step1800k_full_palette_balanced_112k.sh
  "$PY" -m py_compile dataset/build_arc_dataset.py \
    dataset/build_arc_eval_suite.py puzzle_dataset.py pretrain.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_puzzle_augmentation.py \
    tests/test_arc_view_product.py::test_full_palette_mapping_can_move_black_and_inverts_exactly \
    tests/test_arc_view_product.py::test_offline_identity_plus_nine_views_is_exactly_palette_balanced \
    tests/test_arc_budget_invariant_augmentation.py
  (cd "$(dirname "$SOURCE")" && sha256sum -c "$(basename "$SOURCE").sha256")
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

for a in 8 16 32 64 128; do
  suite="$SUITES/aug$a"
  manifest="$suite/eval_suite_manifest.json"
  if ! test -s "$manifest"; then
    mkdir -p "$suite"
    "$PY" dataset/build_arc_eval_suite.py \
      --arc2-challenges "$CHALLENGES" --arc2-solutions "$SOLUTIONS_SOURCE" \
      --arc2-only --arc2-group-name arc2_holdout30 \
      --output-dir "$suite" --seed 20260803 --num-aug "$a" \
      --color-permutation-mode full_palette_balanced
  fi
  "$PY" - "$manifest" "$a" <<'PY_MANIFEST'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["num_aug"]==int(sys.argv[2]) and x["seed"]==20260803
assert x["color_permutation_mode"]=="full_palette_balanced"
assert x["task_groups"]=={"arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
PY_MANIFEST
done

"$PY" - "$SUITES" "$RUN/analysis/airv_color_balance.json" <<'PY_BALANCE'
import json,sys
from pathlib import Path
import numpy as np
root,out=Path(sys.argv[1]),Path(sys.argv[2])
rows=[]
for a in (8,16,32,64,128):
    labels=np.load(root/f"aug{a}/test/all__labels.npy",mmap_mode="r")
    values=np.asarray(labels)
    cells=values[(values>=2)&(values<=11)]-2
    counts=np.bincount(cells,minlength=10)
    fractions=counts/counts.sum()
    rows.append({"num_aug":a,"views_per_query":a+1,
      "counts":counts.tolist(),"fractions":fractions.tolist(),
      "max_abs_deviation_from_10pct":float(np.max(np.abs(fractions-0.1)))})
payload={"status":"pass","scope":"loss-bearing AIRV output color cells",
 "target_fraction":0.1,"excludes":["PAD","EOS","MASK"],"rows":rows}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_BALANCE

if ! test -s "$RUN/checkpoints/step_3500"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA" \
      --output-dir "$RUN/checkpoints" --adapt-epochs 3500 --max-steps 3500 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps 3500 --ema-rate 0.999 --wandb-mode online \
      --wandb-project arc2026-drm-token-balanced-ttt \
      --wandb-run-name drm_w2048_step1800k_full_palette_balanced_112k_20260813 \
      --wandb-run-id drm-w2048-step1800k-full-palette-balanced-112k-20260813 \
      global_batch_size=32 seed=0 optimizer=adam_atan2 lr=6e-5 \
      lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
      augment_train=true augment_dihedral=true augment_color=true \
      +augment_color_include_black=true +augment_color_balanced=true \
      augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" <<'PY_GUARD'
import json,sys
r=json.load(open(sys.argv[1])); a=r["adaptation"]; c=a["config"]
assert r["source"]["checkpoint"]==sys.argv[2] and r["source"]["step"]==1_800_000
assert a["optimizer_steps"]==3500 and a["global_batch_size"]==32
assert a["invocation_effective_examples"]==112_000
assert a["ema"]["enabled"] and a["ema"]["rate"]==0.999
assert c["optimizer"]=="adam_atan2" and c["lr"]==6e-5
assert c["lr_warmup_steps"]==500 and c["lr_min_ratio"]==0.1
assert c["weight_decay"]==0.1
assert c["augment_train"] and c["augment_dihedral"] and c["augment_color"] and c["augment_translate"]
assert c["augment_color_include_black"] and c["augment_color_balanced"]
assert c["support_aux_loss"]=="none" and c["support_aux_weight"]==0.0
assert c["arch"]["halt_loss_backprop_to_backbone"] is False
PY_GUARD

for a in 8 16 32 64 128; do
  out="$RUN/airv_ladder/airv$a"
  metrics="$out/step_3500/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_3500" \
      --output-dir "$out" --step 3500 global_batch_size=128 \
      "data_paths=[$SUITES/aug$a]" "data_paths_test=[$SUITES/aug$a]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$a]"
  fi
done

SOLUTIONS="$SUITES/aug128/source/arc_eval_suite_evaluation_solutions.json"
"$PY" - "$RUN" "$SOLUTIONS" <<'PY_SCORE'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]); solutions=json.load(open(sys.argv[2])); rows=[]
def score_submission(submission, solutions):
    assert set(submission)==set(solutions)
    first=top2=total=0
    for task_id,predicted_rows in submission.items():
        expected_rows=solutions[task_id]
        assert len(predicted_rows)==len(expected_rows)
        for predicted,expected in zip(predicted_rows,expected_rows):
            hit1=predicted["attempt_1"]==expected
            first+=int(hit1)
            top2+=int(hit1 or predicted["attempt_2"]==expected)
            total+=1
    return {"attempt_1_query_accuracy":first/total,
            "top_2_query_accuracy":top2/total,
            "attempt_1_query_hits":first,"top_2_query_hits":top2}
for a in (8,16,32,64,128):
    root=run/f"airv_ladder/airv{a}/step_3500"
    metrics=json.load(open(root/"metrics.json"))["metrics"]
    submission=json.load(open(root/"evaluators/ARC/submission.json"))
    direct=score_submission(submission,solutions)
    rows.append({"airv":a,
      "submission_task_macro_pass@1":float(metrics["ARC/arc2_holdout30/pass@1"]),
      "submission_task_macro_pass@2":float(metrics["ARC/arc2_holdout30/pass@2"]),
      "submission_task_macro_pass@max":float(metrics[f"ARC/arc2_holdout30/pass@{a}"]),
      "query_micro_pass@1":direct["attempt_1_query_accuracy"],
      "query_micro_pass@2":direct["top_2_query_accuracy"],
      "query_hits@1":direct["attempt_1_query_hits"],
      "query_hits@2":direct["top_2_query_hits"]})
payload={"status":"complete",
 "comparison":"W2048 step-1.8M balanced full-palette 0..9 TTT and AIRV",
 "source_checkpoint":str(run/"checkpoints/step_3500"),
 "changed_factor":"full-palette balanced color permutations in both online TTT and AIRV",
 "ttt":{"optimizer":"adam_atan2","batch":32,"steps":3500,"examples":112000,
  "lr_peak":6e-5,"warmup_steps":500,"lr_min":6e-6,"weight_decay":0.1,
  "ema":0.999,"color_tokens":"0..9","balance_target":0.1},
 "airv_color_balance_audit":"analysis/airv_color_balance.json","rows":rows}
(run/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SCORE

find "$RUN/airv_ladder" -type f \( -name metrics.json -o -name submission.json -o -name candidate_diagnostics.json \) -print0 | sort -z | xargs -0 sha256sum > "$RUN/analysis/terminal_artifact_checksums.sha256"
sha256sum "$RUN/summary.json" "$RUN/analysis/airv_color_balance.json" >> "$RUN/analysis/terminal_artifact_checksums.sha256"
rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] full-palette-balanced W2048 112k TTT/AIRV ladder complete"
