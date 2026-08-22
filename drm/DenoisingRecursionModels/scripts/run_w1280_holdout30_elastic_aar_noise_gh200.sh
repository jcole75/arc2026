#!/usr/bin/env bash
set -Eeuo pipefail

# Pretrained width-1280 ARC2 holdout30 factorial:
# elastic+edit x attack-only AAR x recurrent weight noise 0.001.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE="${DRM_W1280_H30_SOURCE:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_575000}"
DATA="${DRM_W1280_H30_DATA:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
OUTPUT_ROOT="${DRM_W1280_H30_OUTPUT_ROOT:-$REMOTE_BASE/runs/w1280_holdout30_elastic_aar_noise_20260731}"
SPEED_BATCHES="${DRM_W1280_H30_SPEED_BATCHES:-64 96 128 160}"
EVAL_BATCH="${DRM_W1280_H30_EVAL_BATCH:-160}"
WANDB_MODE="${DRM_W1280_H30_WANDB_MODE:-online}"
ARMS="control weight001 attack attack_weight001"
DRY_RUN=0

if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

declare -A CONFIG=(
  [control]=cfg_full_ttt_airv_support_w1280_c4_elastic_edit_arc2_holdout30_eval
  [weight001]=cfg_full_ttt_airv_support_w1280_c4_elastic_edit_weight001_arc2_holdout30_eval
  [attack]=cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_arc2_holdout30_eval
  [attack_weight001]=cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_weight001_arc2_holdout30_eval
)

blocked() {
  local status=$?
  trap - ERR INT TERM
  if [[ "$DRY_RUN" == 0 ]]; then
    mkdir -p "$OUTPUT_ROOT"
    printf '[%s] width-1280 holdout30 factorial failed status=%s\n' "$(date -Is)" "$status" \
      | tee -a "$OUTPUT_ROOT/BLOCKED"
  fi
  (( status != 0 )) || status=1
  exit "$status"
}
trap blocked ERR INT TERM

preflight() {
  for path in "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
    "$ROOT_DIR/evaluate_checkpoint.py" \
    "$ROOT_DIR/scripts/verify_w1280_holdout30_factorial_step_zero.py"; do
    [[ -e "$path" ]] || { echo "missing dependency: $path" >&2; return 1; }
  done
  "$PYTHON_BIN" - "$ROOT_DIR" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1]); sys.path.insert(0,str(root))
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
expected={
 "control":("cfg_full_ttt_airv_support_w1280_c4_elastic_edit_arc2_holdout30_eval","none",0.0),
 "weight001":("cfg_full_ttt_airv_support_w1280_c4_elastic_edit_weight001_arc2_holdout30_eval","none",0.001),
 "attack":("cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_arc2_holdout30_eval","attack_only",0.0),
 "attack_weight001":("cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_weight001_arc2_holdout30_eval","attack_only",0.001),
}
with initialize_config_dir(config_dir=str(root/"configs"),version_base=None):
 for arm,(name,mode,noise) in expected.items():
  cfg=compose(config_name=name); a=cfg.arch
  assert int(a.hidden_size)==1280 and int(a.H_cycles)==3 and int(a.L_cycles)==4 and int(a.L_layers)==2
  assert tuple(a.elastic_recurrence_depths)==(2,3,4,5,6)
  assert bool(a.dense_edit_logit_prior) and str(a.dense_edit_logit_prior_mode)=="observed_only_neutral"
  assert str(OmegaConf.select(a,"adversarial_assistant_mode",default="none"))==mode
  assert float(OmegaConf.select(a,"training_recurrent_weight_noise_relative_std",default=0.0))==noise
  assert list(cfg.evaluators[0].pass_Ks)==[1,2,5,10,100,300]
print("verified width-1280 holdout30 factorial configs")
PY
  if [[ "$DRY_RUN" == 0 ]]; then
    [[ -f "$SOURCE" ]] || { echo "missing source checkpoint: $SOURCE" >&2; return 1; }
    [[ -f "$DATA/train/dataset.json" && -f "$DATA/test/dataset.json" ]] || {
      echo "missing holdout30 dataset: $DATA" >&2; return 1;
    }
    "$PYTHON_BIN" - "$SOURCE" <<'PY'
import sys,torch
p=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
assert int(p["step"])==575000 and p.get("optimizer_state_dicts"), "source must be optimizer-bearing step575000"
print("validated optimizer-bearing width-1280 step575000")
PY
  fi
}

preflight
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[dry-run] verified factorial contract; no artifacts or GPU work"
  exit 0
fi

[[ "${DRM_W1280_H30_AUTHORIZED:-0}" == 1 ]] || {
  echo "set DRM_W1280_H30_AUTHORIZED=1 for the authorized queue" >&2; exit 1;
}
mkdir -p "$OUTPUT_ROOT"
[[ ! -e "$OUTPUT_ROOT/BLOCKED" ]] || { echo "root is BLOCKED" >&2; exit 1; }
[[ ! -e "$OUTPUT_ROOT/COMPLETE" ]] || { echo "already complete"; exit 0; }
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_DIR="$OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

"$PYTHON_BIN" - "$OUTPUT_ROOT/program_manifest.json" "$SOURCE" "$DATA" "$SPEED_BATCHES" <<'PY'
import hashlib,json,sys
from pathlib import Path
out,source,data,batches=sys.argv[1:]
source=Path(source); data=Path(data)
payload={
 "schema_version":1,
 "purpose":"pretrained width1280 elastic+edit x attack-only x weight-noise0.001 on ARC2 holdout30",
 "source_checkpoint":str(source),
 "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
 "source_step":575000,
 "data":str(data),
 "arms":["control","weight001","attack","attack_weight001"],
 "elastic_depths":[2,3,4,5,6],
 "mean_physical_layer_applications_per_core":30,
 "optimizer":{"name":"muon","muon_lr":0.002,"auxiliary_lr":0.0001,"momentum":0.95},
 "weight_noise":{"relative_rms":0.001,"warmup_steps":100,"anneal_start":3000,"anneal_end":4000},
 "attack":{"mode":"attack_only","rank":128,"epsilon":0.05,"grl_weight":0.25,"probability":0.5,"warmup_steps":250},
 "speed_batches":[int(x) for x in batches.split()],
 "quality_steps":[1000,4000],
 "evaluation":"clean live+EMA AIRV-300; report pass@1, pass@2, pass@32, accuracy, loss",
}
path=Path(out); text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
if path.exists() and path.read_text()!=text: raise SystemExit("immutable manifest mismatch")
path.write_text(text)
PY

if [[ ! -s "$OUTPUT_ROOT/step_zero_equivalence.json" ]]; then
  "$PYTHON_BIN" "$ROOT_DIR/scripts/verify_w1280_holdout30_factorial_step_zero.py" \
    --checkpoint "$SOURCE" --data-path "$DATA" \
    --output "$OUTPUT_ROOT/step_zero_equivalence.json" --batch-size 2
fi

train_args() {
  local arm="$1" out="$2" steps="$3"
  TRAIN_ARGS=(
    "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py"
    --config-name "${CONFIG[$arm]}" --checkpoint "$SOURCE" --data-path "$DATA"
    --output-dir "$out" --adapt-epochs 30000 --max-steps "$steps"
    --checkpoint-every 250 --recovery-keep 20 --ema-snapshot-steps "$steps"
    --log-every 100 --wandb-mode "$WANDB_MODE"
    --wandb-run-name "w1280_h30_${arm}_step${steps}_b${TRAIN_BATCH}_seed0"
    "global_batch_size=$TRAIN_BATCH" "++disable_compile=true"
    optimizer=muon lr=0.0001 muon_lr=0.002 muon_momentum=0.95
    weight_decay=0.1 ema=true ema_rate=0.999 lr_warmup_steps=0 lr_min_ratio=1.0
    save_optimizer_state=true seed=0
  )
}

# Batch optimization is run on the largest arm; all other arms fit if it does.
mkdir -p "$OUTPUT_ROOT/speed"
for batch in $SPEED_BATCHES; do
  out="$OUTPUT_ROOT/speed/attack_weight001_b${batch}"
  [[ -s "$out/finetune_report.json" || -s "$out/OOM" ]] && continue
  TRAIN_BATCH="$batch"; train_args attack_weight001 "$out" 35
  TRAIN_ARGS+=(--timing-warmup-steps 10 --record-step-timings)
  # Put the probe in an if-condition so the global ERR trap does not convert
  # an intentional batch-sweep OOM into a program-level failure.
  if WANDB_MODE=disabled "${TRAIN_ARGS[@]}" >"$out.log" 2>&1; then
    status=0
  else
    status=$?
  fi
  if (( status != 0 )); then
    mkdir -p "$out"
    if grep -Eqi 'out of memory|CUDA error.*memory' "$out.log"; then
      printf 'batch=%s status=%s\n' "$batch" "$status" >"$out/OOM"
    else
      echo "non-OOM speed failure for batch $batch" >&2; exit "$status"
    fi
  fi
done

"$PYTHON_BIN" - "$OUTPUT_ROOT" $SPEED_BATCHES <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); batches=map(int,sys.argv[2:]); rows=[]
for b in batches:
 p=root/"speed"/f"attack_weight001_b{b}"/"finetune_report.json"
 if not p.is_file(): continue
 x=json.loads(p.read_text()); mem=float(x["memory"]["cuda_peak_reserved_gib"])
 eps=float(x["timing_window"]["examples_per_second"])
 rows.append({"batch":b,"peak_reserved_gib":mem,"examples_per_second":eps})
safe=[r for r in rows if r["peak_reserved_gib"]<=86.0]
if not safe: raise SystemExit(f"no batch retains >=10% GH200 VRAM headroom: {rows}")
winner=max(safe,key=lambda r:(r["examples_per_second"],r["batch"]))
payload={"schema_version":1,"rows":rows,"selected_batch":winner["batch"],"headroom_limit_gib":86.0}
(root/"batch_selection.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2))
PY
TRAIN_BATCH="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$OUTPUT_ROOT/batch_selection.json")"

evaluate_arm() {
  local arm="$1"
  local step="$2"
  local view="$3"
  local root="$OUTPUT_ROOT/arms/$arm"
  local checkpoint="$root/step_$step"
  [[ "$view" == live ]] && checkpoint="$root/training_state_step_${step}.pt"
  local out="$root/eval_${view}_step_${step}"
  [[ -s "$out/step_${step}/metrics.json" ]] && return
  "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" --config-name "${CONFIG[$arm]}" \
    --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
    "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
    eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' "++disable_compile=true"
}

train_arm() {
  local arm="$1"
  local target="$2"
  local resume="$3"
  local out="$OUTPUT_ROOT/arms/$arm"
  TRAIN_BATCH="$TRAIN_BATCH"; train_args "$arm" "$out" "$target"
  [[ "$resume" == 1 ]] && TRAIN_ARGS+=(--resume)
  "${TRAIN_ARGS[@]}"
  mkdir -p "$out/reports"
  cp "$out/finetune_report.json" "$out/reports/finetune_report_step_${target}.json"
  for view in live ema; do evaluate_arm "$arm" "$target" "$view"; done
}

for arm in $ARMS; do train_arm "$arm" 1000 0; done

"$PYTHON_BIN" - "$OUTPUT_ROOT" $ARMS <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); arms=sys.argv[2:]; rows=[]
for arm in arms:
 views=[]
 for view in ("live","ema"):
  p=root/"arms"/arm/f"eval_{view}_step_1000"/"step_1000"/"metrics.json"
  x=json.loads(p.read_text())["metrics"]; overall=x["all"]
  get=lambda k: float(x.get(f"ARC/arc2_holdout30/pass@{k}",x[f"ARC/pass@{k}"]))
  views.append({"view":view,"pass@1":get(1),"pass@2":get(2),"pass@32":get(32),
                "accuracy":float(overall["accuracy"]),"lm_loss":float(overall["lm_loss"])})
 aggregate=sum(v["pass@1"]+v["pass@2"]+v["pass@32"] for v in views)
 rows.append({"arm":arm,"views":views,"aggregate_pass_sum":aggregate,
              "mean_accuracy":sum(v["accuracy"] for v in views)/2,
              "mean_lm_loss":sum(v["lm_loss"] for v in views)/2})
candidates=[r for r in rows if r["arm"]!="control"]
winner=max(candidates,key=lambda r:(r["aggregate_pass_sum"],r["mean_accuracy"],-r["mean_lm_loss"]))["arm"]
payload={"schema_version":1,"ranking":"live+EMA pass@1+2+32, accuracy, inverse loss",
         "rows":rows,"promoted_candidate":winner}
(root/"selection_1k.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2))
PY
winner="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["promoted_candidate"])' "$OUTPUT_ROOT/selection_1k.json")"
train_arm control 4000 1
train_arm "$winner" 4000 1

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$winner" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); winner=sys.argv[2]; rows=[]
for arm in ("control",winner):
 for step in (1000,4000):
  for view in ("live","ema"):
   x=json.loads((root/"arms"/arm/f"eval_{view}_step_{step}"/f"step_{step}"/"metrics.json").read_text())["metrics"]
   overall=x["all"]; get=lambda k: float(x.get(f"ARC/arc2_holdout30/pass@{k}",x[f"ARC/pass@{k}"]))
   rows.append({"arm":arm,"step":step,"view":view,"pass@1":get(1),"pass@2":get(2),
                "pass@32":get(32),"accuracy":float(overall["accuracy"]),"lm_loss":float(overall["lm_loss"])})
payload={"schema_version":1,"promoted_candidate":winner,"results":rows}
(root/"final_summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
(root/"COMPLETE.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
(root/"COMPLETE").write_text("complete\n")
print(json.dumps(payload,indent=2))
PY
trap - ERR INT TERM
echo "width-1280 holdout30 factorial complete"
