#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_RUN="$BASE/runs/drm_w2048_continuation_dev50_comparison_20260813"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_continuation_dev50_airv32_20260813}"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
STEP=400
EVAL_BATCH=192
EVAL_SEED=20260810

declare -A CHECKPOINTS=(
  [ordinary_1675]="$SOURCE_RUN/ttt/ordinary_1675/step_400"
  [ordinary_1700]="$SOURCE_RUN/ttt/ordinary_1700/step_400"
  [conjoint_1700]="$SOURCE_RUN/ttt/conjoint_1700/step_400"
)

mkdir -p "$RUN/evals"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another AIRV-32 confirmation owns the lock"; exit 0; }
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

test -s "$SOURCE_RUN/summary.json"
test -s "$DATA/eval_suite_manifest.json"
"$PY" - "$SOURCE_RUN/summary.json" "$DATA/eval_suite_manifest.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2]))
assert s["status"]=="complete" and s["scope"]=="reduced dev50 AIRV-8"
assert d["num_aug"]==32 and d["seed"]==20260810
assert d["task_groups"]=={
 "arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
 "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
PY

for tag in ordinary_1675 ordinary_1700 conjoint_1700; do
  checkpoint="${CHECKPOINTS[$tag]}"
  test -s "$checkpoint"
  config="$BASE_CONFIG"
  [[ "$tag" == conjoint_* ]] && config="$CONJOINT_CONFIG"
  out="$RUN/evals/$tag/airv32"
  metrics="$out/step_$STEP/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$config" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$STEP" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]" \
      +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$checkpoint" <<'PY'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); assert x["step"]==400 and x["checkpoint"]==sys.argv[2]
m=x["metrics"]
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,10,32): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY
done

"$PY" - "$RUN" "$SOURCE_RUN/summary.json" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); airv8=json.load(open(sys.argv[2]))
def row(tag):
    p=root/f"evals/{tag}/airv32/step_400/metrics.json"
    x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    return {"tag":tag,
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,32)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,10,32)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,10,32)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "covered_queries":sum(r.get("correct_rank") is not None for r in q)}
rows=[row(t) for t in ("ordinary_1675","ordinary_1700","conjoint_1700")]
def score(r):
    return (r["arc2_holdout30"]["pass@2"],r["combined"]["pass@2"],
            r["arc2_holdout30"]["pass@32"],r["combined"]["pass@32"],r["cell_accuracy"])
winner=max(rows,key=score)
payload={"status":"complete","scope":"reduced dev50 AIRV-32",
 "source_airv8_summary":sys.argv[2],"rows":rows,"winner":winner,
 "selection":"ARC2 p2, combined p2, ARC2 p32, combined p32, cell accuracy"}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY

rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
