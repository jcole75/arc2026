#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
ORDINARY="$BASE/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812"
CONJOINT="$BASE/checkpoints/drm_w2048_conjoint_continuation_1650k_to1700k_20260812"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_continuation_dev50_comparison_20260813}"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
TTT_STEPS=400
TTT_BATCH=64
TTT_LR=6e-5
EMA_RATE=0.996
EVAL_BATCH=192
EVAL_SEED=20260810

declare -A CHECKPOINTS=(
  [ordinary_1675]="$ORDINARY/step_1675000"
  [ordinary_1700]="$ORDINARY/step_1700000"
  [conjoint_1675]="$CONJOINT/step_1675000"
  [conjoint_1700]="$CONJOINT/step_1700000"
)
declare -A SHAS=(
  [ordinary_1675]=4ccbc15e5ccfc40560e597d4eb3c4b857fe5b83e855ec960c791a929051a0038
  [ordinary_1700]=d076750b978a172f78c6db43ab216155f74e3b2d7bb33edc2dc053ee097988e3
  [conjoint_1675]=71da0abddfeb933e3e80e6691cfeb5da96dcb9735796505d8f2a5a2f4261a403
  [conjoint_1700]=226b531d321f5f6c6adefe0e303e89c93a86a59c9db37f5f3f801f31adba2b20
)

mkdir -p "$RUN"/{ttt,evals,analysis,wandb,torchinductor_cache}
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another continuation evaluation owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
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
  test -s "${CHECKPOINTS[$tag]}" || { echo "missing $tag checkpoint" >&2; exit 1; }
  echo "${SHAS[$tag]}  ${CHECKPOINTS[$tag]}" | sha256sum -c -
done
for p in "$DATA/eval_suite_manifest.json" "$EVAL8/eval_suite_manifest.json"; do
  test -s "$p" || { echo "missing suite manifest $p" >&2; exit 1; }
done

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_continuation_dev50_comparison.sh
  "$PY" -m py_compile finetune_checkpoint.py evaluate_checkpoint.py \
    scripts/audit_ttt_data_separation.py \
    scripts/audit_finetune_input_denoising_endpoint.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_puzzle_augmentation.py tests/test_input_denoising_adapter.py \
    tests/test_audit_ttt_data_separation.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_finetune_checkpoint.py -k 'online or ema or snapshot'
  "$PY" - "$DATA/eval_suite_manifest.json" "$EVAL8/eval_suite_manifest.json" <<'PY'
import json,sys
expected={"arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
          "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
for path,views in zip(sys.argv[1:],(0,8)):
    x=json.load(open(path)); assert x["seed"]==20260810
    assert x["num_aug"]==views and x["task_groups"]==expected
PY
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source "$ROOT/finetune_checkpoint.py" \
    --data-root "$DATA" --output "$RUN/ttt_data_separation_audit.json" >/dev/null
  "$PY" - "$RUN/ttt_data_separation_audit.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="pass"
assert x["train_rows"]==174 and x["test_query_rows"]==70
assert x["query_labels_loaded_by_adaptation"] is False
PY
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

run_arm() {
  local tag="$1"
  local source="${CHECKPOINTS[$tag]}"
  local config="$BASE_CONFIG"
  local -a overrides=()
  if [[ "$tag" == conjoint_* ]]; then
    config="$CONJOINT_CONFIG"
    overrides+=(arch.input_denoising_anneal_start_fraction=0.5)
    overrides+=(arch.input_denoising_anneal_end_fraction=0.9)
  fi
  local out="$RUN/ttt/$tag"
  local adapted="$out/step_$TTT_STEPS"
  mkdir -p "$out"
  if ! test -s "$adapted"; then
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
      "$PY" -u finetune_checkpoint.py --config-name "$config" \
        --checkpoint "$source" --data-path "$DATA" --output-dir "$out" \
        --online-steps "$TTT_STEPS" --log-every 25 --checkpoint-every 400 \
        --recovery-keep 1 --ema-rate "$EMA_RATE" --wandb-mode online \
        --wandb-project arc2026-drm-pretrain \
        --wandb-run-name "drm_w2048_continuation_${tag}_ttt25k_20260813" \
        --wandb-run-id "drm-w2048-continuation-${tag}-ttt25k-20260813" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr="$TTT_LR" \
        lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 seed=20260812 \
        augment_train=true augment_dihedral=true augment_color=true \
        augment_translate=true "${overrides[@]}"
  fi
  "$PY" - "$out/finetune_report.json" "$source" "$tag" <<'PY'
import json,sys
from pathlib import Path
x=json.load(open(sys.argv[1])); a=x["adaptation"]; c=a["config"]
assert str(x["source"]["checkpoint"])==sys.argv[2]
assert a["optimizer_steps"]==400 and a["support_complete_puzzles"] is True
assert 24000 <= int(a["invocation_effective_examples"]) <= 26000
assert c["global_batch_size"]==64 and c["optimizer"]=="adam_atan2"
assert float(c["lr"])==6e-5 and int(c["lr_warmup_steps"])==0
assert a["ema"]["enabled"] is True and float(a["ema"]["rate"])==0.996
for key in ("augment_train","augment_dihedral","augment_color","augment_translate"):
    assert c[key] is True
if sys.argv[3].startswith("conjoint_"):
    assert c["arch"]["input_denoising"] is True
    assert c["arch"]["input_denoising_anneal_start_fraction"]==0.5
    assert c["arch"]["input_denoising_anneal_end_fraction"]==0.9
assert Path(sys.argv[1]).parent.joinpath("step_400").is_file()
PY
  if [[ "$tag" == conjoint_* ]]; then
    "$PY" scripts/audit_finetune_input_denoising_endpoint.py \
      --report "$out/finetune_report.json" \
      --output "$out/input_denoising_endpoint_audit.json" \
      --expected-step "$TTT_STEPS"
  fi

  local eval_out="$RUN/evals/$tag/airv8"
  local metrics="$eval_out/step_$TTT_STEPS/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$config" --checkpoint "$adapted" \
      --output-dir "$eval_out" --step "$TTT_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL8]" \
      "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,8]" \
      +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$adapted" <<'PY'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); assert x["step"]==400 and x["checkpoint"]==sys.argv[2]
m=x["metrics"]
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY
  find "$out" -maxdepth 1 -type f -name 'training_state_step_*.pt' -delete
}

for tag in ordinary_1675 conjoint_1675 ordinary_1700 conjoint_1700; do
  run_arm "$tag"
done

"$PY" - "$RUN" "${CHECKPOINTS[ordinary_1675]}" "${CHECKPOINTS[ordinary_1700]}" \
  "${CHECKPOINTS[conjoint_1675]}" "${CHECKPOINTS[conjoint_1700]}" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); sources=dict(zip(
    ("ordinary_1675","ordinary_1700","conjoint_1675","conjoint_1700"),
    map(Path,sys.argv[2:])))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def row(tag):
    p=root/f"evals/{tag}/airv8/step_400/metrics.json"
    x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    return {"tag":tag,"pretraining_checkpoint":str(sources[tag]),
      "pretraining_sha256":sha(sources[tag]),
      "ttt_checkpoint":x["checkpoint"],"effective_ttt_examples":25078,
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "covered_queries":sum(r.get("correct_rank") is not None for r in q)}
rows=[row(t) for t in ("ordinary_1675","conjoint_1675","ordinary_1700","conjoint_1700")]
by={r["tag"]:r for r in rows}
def score(r):
    return (r["arc2_holdout30"]["pass@2"],r["combined"]["pass@2"],
            r["arc2_holdout30"]["pass@8"],r["combined"]["pass@8"],r["cell_accuracy"])
winner=max(rows,key=score)
comparisons={
 "conjoint_minus_ordinary_1675":[score(by["conjoint_1675"])[i]-score(by["ordinary_1675"])[i] for i in range(5)],
 "conjoint_minus_ordinary_1700":[score(by["conjoint_1700"])[i]-score(by["ordinary_1700"])[i] for i in range(5)],
}
payload={"status":"complete","scope":"reduced dev50 AIRV-8",
 "protocol":"400-update 25k-example online complete-task LOO TTT; EMA 0.996",
 "query_labels_loaded_by_ttt":False,
 "selection":"ARC2 p2, combined p2, ARC2 p8, combined p8, cell accuracy",
 "rows":rows,"comparisons":comparisons,"winner":winner}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY

rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
