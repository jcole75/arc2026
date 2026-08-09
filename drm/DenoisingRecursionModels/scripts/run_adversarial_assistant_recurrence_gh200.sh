#!/usr/bin/env bash
set -euo pipefail

# Fail-closed AAR falsification program.  This script intentionally does not
# place itself in a queue: it needs a model/API upgrade and a fresh explicit
# scheduling decision after reverse/noise results are available.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" && -x "$ROOT_DIR/../../.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/../../.venv/bin/python"
fi
SOURCE_CHECKPOINT="${DRM_AAR_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_AAR_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
EASY_DATA="${DRM_AAR_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_AAR_HARD_DATA:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
OUTPUT_ROOT="${DRM_AAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730}"
SPEED_BATCHES="${DRM_AAR_SPEED_BATCHES:-64 96 128 160 192}"
EVAL_BATCH="${DRM_AAR_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_AAR_WANDB_MODE:-online}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

ARMS="shared_edit assistant_only attack_only aar innovation_assistant reconstruction_only"
declare -A EASY_CONFIG=(
  [shared_edit]=cfg_local_arc1_easy_support_w1024_c4_aar_shared_edit_halt_detached_eval
  [assistant_only]=cfg_local_arc1_easy_support_w1024_c4_aar_assistant_only_edit_halt_detached_eval
  [attack_only]=cfg_local_arc1_easy_support_w1024_c4_aar_attack_only_edit_halt_detached_eval
  [aar]=cfg_local_arc1_easy_support_w1024_c4_aar_edit_halt_detached_eval
  [innovation_assistant]=cfg_local_arc1_easy_support_w1024_c4_innovation_assistant_edit_halt_detached_eval
  [reconstruction_only]=cfg_local_arc1_easy_support_w1024_c4_reconstruction_only_edit_halt_detached_eval
)
declare -A NEXT_CONFIG=(
  [shared_edit]=cfg_local_arc1_easy_next_support_w1024_c4_aar_shared_edit_halt_detached_eval
  [assistant_only]=cfg_local_arc1_easy_next_support_w1024_c4_aar_assistant_only_edit_halt_detached_eval
  [attack_only]=cfg_local_arc1_easy_next_support_w1024_c4_aar_attack_only_edit_halt_detached_eval
  [aar]=cfg_local_arc1_easy_next_support_w1024_c4_aar_edit_halt_detached_eval
  [innovation_assistant]=cfg_local_arc1_easy_next_support_w1024_c4_innovation_assistant_edit_halt_detached_eval
  [reconstruction_only]=cfg_local_arc1_easy_next_support_w1024_c4_reconstruction_only_edit_halt_detached_eval
)

FINETUNE="$ROOT_DIR/finetune_checkpoint.py"
EVALUATOR="$ROOT_DIR/evaluate_checkpoint.py"
STEPZERO="$ROOT_DIR/scripts/verify_adversarial_assistant_step_zero.py"
SUMMARY="$ROOT_DIR/scripts/summarize_aar_program.py"
TELEMETRY="$ROOT_DIR/scripts/summarize_aar_telemetry.py"
TRANSITIONS="$ROOT_DIR/scripts/report_aar_cell_transitions.py"

run() {
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

run_speed_probe() {
  local failure_marker="$1"
  shift
  if [[ "$DRY_RUN" == 1 ]]; then
    run "$@"
    return 0
  fi
  set +e
  "$@"
  local status=$?
  set -e
  if (( status != 0 )); then
    printf 'status=%s\n' "$status" >"$failure_marker"
    echo "[speed] preserved failed/OOM probe: $failure_marker status=$status" >&2
  fi
  return 0
}

write_manifest() {
  local output="$1"
  "$PYTHON_BIN" - "$ROOT_DIR" "$output" "$SOURCE_CHECKPOINT" \
    "$SOURCE_SHA256" "$EASY_DATA" "$HARD_DATA" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(sys.argv[1]); output = Path(sys.argv[2])
source_checkpoint = Path(sys.argv[3]); source_expected_sha = sys.argv[4]
easy_data = Path(sys.argv[5]); hard_data = Path(sys.argv[6])

def sha256(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

specs = {
 "shared_edit": (
     "cfg_local_arc1_easy_support_w1024_c4_aar_shared_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_aar_shared_edit_halt_detached_eval",
     "none", 64),
 "assistant_only": (
     "cfg_local_arc1_easy_support_w1024_c4_aar_assistant_only_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_aar_assistant_only_edit_halt_detached_eval",
     "assistant_only", 128),
 "attack_only": (
     "cfg_local_arc1_easy_support_w1024_c4_aar_attack_only_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_aar_attack_only_edit_halt_detached_eval",
     "attack_only", 128),
 "aar": (
     "cfg_local_arc1_easy_support_w1024_c4_aar_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_aar_edit_halt_detached_eval",
     "aar", 64),
 "innovation_assistant": (
     "cfg_local_arc1_easy_support_w1024_c4_innovation_assistant_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_innovation_assistant_edit_halt_detached_eval",
     "none", 64),
 "reconstruction_only": (
     "cfg_local_arc1_easy_support_w1024_c4_reconstruction_only_edit_halt_detached_eval",
     "cfg_local_arc1_easy_next_support_w1024_c4_reconstruction_only_edit_halt_detached_eval",
     "none", 64),
}
arms = {}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
  for arm, (easy_name, next_name, mode, rank) in specs.items():
    resolved_arches = {}
    for suite, name in (("easy24", easy_name), ("next24", next_name)):
      arch = compose(config_name=name).arch
      assert int(arch.hidden_size) == 1024 and int(arch.L_layers) == 2
      assert int(arch.H_cycles) == 3 and int(arch.L_cycles) == 4
      assert str(arch.recurrent_layer_schedule) == "all"
      assert bool(arch.dense_edit_logit_prior)
      assert str(arch.dense_edit_logit_prior_mode) == "observed_only_neutral"
      assert str(arch.adversarial_assistant_mode) == mode
      assert int(arch.adversarial_assistant_rank) == rank
      if arm == "innovation_assistant":
          assert bool(arch.observed_innovation_assistant)
          assert bool(arch.observed_innovation_feedback)
          assert int(arch.observed_innovation_rank) == 64
          assert float(arch.observed_innovation_aux_weight) == 0.01
      if arm == "reconstruction_only":
          assert bool(arch.observed_innovation_assistant)
          assert not bool(arch.observed_innovation_feedback)
          assert int(arch.observed_innovation_rank) == 64
          assert float(arch.observed_innovation_aux_weight) == 0.01
      calls = int(arch.H_cycles) * (int(arch.L_cycles) + 1) * int(arch.L_layers)
      assert calls == 30
      resolved_arches[suite] = OmegaConf.to_container(arch, resolve=True)
    assert resolved_arches["easy24"] == resolved_arches["next24"]
    arms[arm] = {
        "config_names": {"easy24": easy_name, "next24": next_name},
        "mode": mode,
        "rank": rank,
        "transformer_calls_per_core": 30,
        "resolved_arch": resolved_arches["easy24"],
    }

code_paths = {
 "runner": root/"scripts"/"run_adversarial_assistant_recurrence_gh200.sh",
 "model": root/"models"/"recursive_reasoning"/"rm.py",
 "losses": root/"models"/"losses.py",
 "adversarial_assistant": root/"models"/"adversarial_assistant.py",
 "observed_innovation_assistant": root/"models"/"observed_innovation_assistant.py",
 "pretrain": root/"pretrain.py",
 "finetune": root/"finetune_checkpoint.py",
 "evaluator": root/"evaluate_checkpoint.py",
 "optimizer": root/"drm_optimizers.py",
 "step_zero_verifier": root/"scripts"/"verify_adversarial_assistant_step_zero.py",
 "summary": root/"scripts"/"summarize_aar_program.py",
 "telemetry": root/"scripts"/"summarize_aar_telemetry.py",
 "cell_transitions": root/"scripts"/"report_aar_cell_transitions.py",
}
data_paths = {
 "easy24_manifest": easy_data/"easy_suite_manifest.json",
 "easy24_train_metadata": easy_data/"train"/"dataset.json",
 "easy24_test_metadata": easy_data/"test"/"dataset.json",
 "next24_manifest": hard_data/"easy_suite_manifest.json",
 "next24_train_metadata": hard_data/"train"/"dataset.json",
 "next24_test_metadata": hard_data/"test"/"dataset.json",
}
for path in (*code_paths.values(), *data_paths.values()):
    if not path.is_file():
        raise SystemExit(f"manifest dependency missing: {path}")

sys.path.insert(0, str(root/"scripts"))
from experiment_runtime_fingerprint import build_runtime_fingerprint

actual_source_sha = (
    sha256(source_checkpoint) if source_checkpoint.is_file() else None
)
if actual_source_sha is not None and actual_source_sha != source_expected_sha:
    raise SystemExit(
        "AAR source SHA mismatch: "
        f"expected={source_expected_sha} actual={actual_source_sha}"
    )

payload = {"schema_version": 1, "purpose": "bounded_adversarial_assistant_recurrence_falsification",
 "call_contract": "3 * (4 THINK + 1 WRITE) * 2 layers = 30", "arms": arms,
 "promotion_rule": "live+EMA p@1/p@2 nonregression; two of +2/24 pass sum, +.005 accuracy, -.05 LM loss; a novel oracle task; and <=3% step time or an evaluated equal-wall-time control",
 "source": {"checkpoint": str(source_checkpoint), "expected_sha256": source_expected_sha,
            "actual_sha256": actual_source_sha},
 "data_roots": {"easy24": str(easy_data), "next24": str(hard_data)},
 "code_sha256": {name: sha256(path) for name, path in code_paths.items()},
 "data_metadata_sha256": {name: sha256(path) for name, path in data_paths.items()},
 "runtime_fingerprint": build_runtime_fingerprint(root, require_muon=True)}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != text: raise SystemExit(f"immutable manifest mismatch: {output}")
output.parent.mkdir(parents=True, exist_ok=True); output.write_text(text)
print(text, end="")
PY
}

require_model_api() {
  local model="$ROOT_DIR/models/recursive_reasoning/rm.py" trainer="$ROOT_DIR/pretrain.py" key
  for key in adversarial_assistant_mode adversarial_assistant_rank adversarial_assistant_epsilon adversarial_assistant_grl_weight adversarial_assistant_attack_probability adversarial_assistant_warmup_steps observed_innovation_assistant observed_innovation_rank observed_innovation_aux_weight observed_innovation_feedback; do
    grep -Fq -- "$key" "$model" || { echo "AAR model API missing $key in $model; fail closed" >&2; exit 1; }
  done
  for key in adversarial_assistant_attack_uniforms adversarial_assistant_train_step; do
    grep -Fq -- "$key" "$trainer" || { echo "AAR deterministic batch-key integration missing $key in $trainer; fail closed" >&2; exit 1; }
  done
}

if [[ "$DRY_RUN" == 1 ]]; then
  require_model_api
  dry_manifest="$(mktemp -d)/architecture_manifest.json"
  write_manifest "$dry_manifest" >/dev/null
  echo "[dry-run] verified the AAR model/trainer API and composed all twelve configs"
  echo "[dry-run] all arms have exactly 30 transformer calls/core"
  echo "[dry-run] would require DRM_AAR_AUTHORIZED=1 before any GPU work"
  exit 0
fi

[[ "${DRM_AAR_AUTHORIZED:-0}" == 1 ]] || { echo "set DRM_AAR_AUTHORIZED=1 only after an explicit scheduling decision" >&2; exit 1; }
mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_DIR="$OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"
for required in "$PYTHON_BIN" "$FINETUNE" "$EVALUATOR" "$STEPZERO" "$SUMMARY" "$TELEMETRY" "$TRANSITIONS" "$SOURCE_CHECKPOINT" "$EASY_DATA/train/dataset.json" "$HARD_DATA/train/dataset.json"; do
  [[ -e "$required" ]] || { echo "missing AAR dependency: $required" >&2; exit 1; }
done
[[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || { echo "AAR source SHA mismatch" >&2; exit 1; }
require_model_api
write_manifest "$OUTPUT_ROOT/architecture_manifest.json"
run "$PYTHON_BIN" "$STEPZERO" --checkpoint "$SOURCE_CHECKPOINT" --data-path "$EASY_DATA" --output "$OUTPUT_ROOT/step0_equivalence.json" --batch-size 4

easy_root="$OUTPUT_ROOT/easy24"
speed_root="$easy_root/speed"
for arm in $ARMS; do
  for batch in $SPEED_BATCHES; do
    out="$speed_root/$arm/batch_$batch"
    [[ -s "$out/finetune_report.json" ]] && continue
    [[ -e "$speed_root/$arm/batch_${batch}.failed" ]] && continue
    [[ ! -e "$out" ]] || { echo "incomplete AAR speed namespace: $out" >&2; exit 1; }
    mkdir -p "$(dirname "$out")"
    run_speed_probe "$speed_root/$arm/batch_${batch}.failed" "$PYTHON_BIN" "$FINETUNE" --config-name "${EASY_CONFIG[$arm]}" --checkpoint "$SOURCE_CHECKPOINT" --data-path "$EASY_DATA" --output-dir "$out" --adapt-epochs 2000 --max-steps 35 --timing-warmup-steps 10 --record-step-timings --checkpoint-every 36 --recovery-keep 1 --log-every 36 --wandb-mode disabled "global_batch_size=$batch" "++disable_compile=true" optimizer=muon lr=0.0001 muon_lr=0.002 muon_momentum=0.95 lr_warmup_steps=0 lr_min_ratio=1.0 save_optimizer_state=false seed=0
  done
done

batch_selection="$OUTPUT_ROOT/batch_selection.json"
"$PYTHON_BIN" - "$speed_root" "$batch_selection" "$ARMS" "$SPEED_BATCHES" <<'PY'
import json, sys
from pathlib import Path
root, output = map(Path, sys.argv[1:3]); arms=sys.argv[3].split(); batches=[int(x) for x in sys.argv[4].split()]
safe={}
for arm in arms:
 for batch in batches:
  path=root/arm/f"batch_{batch}"/"finetune_report.json"
  if not path.is_file(): continue
  report=json.loads(path.read_text())
  memory=report["memory"]; total=float(memory["cuda_total_memory_gib"]); reserved=float(memory["cuda_peak_reserved_gib"])
  if reserved <= .9*total: safe[arm,batch]=float(report["timing_window"]["examples_per_second"])
common=[b for b in batches if all((a,b) in safe for a in arms)]
if not common: raise SystemExit("no AAR common batch has >=10% VRAM headroom for every arm")
peaks={a:max(safe[a,b] for b in common) for a in arms}; near=[b for b in common if all(safe[a,b]>=.97*peaks[a] for a in arms)]
if near:
 selected=max(near); selection_rule="largest_common_within_3pct_of_each_arm_peak"
else:
 selected=max(common,key=lambda b:(min(safe[a,b]/peaks[a] for a in arms),b))
 selection_rule="maximin_relative_throughput_then_larger_batch"
payload={"schema_version":1,"selected_batch":selected,"common_safe_batches":common,"minimum_headroom_fraction":.10,"selection_rule":selection_rule,"selected_examples_per_second":{a:safe[a,selected] for a in arms}}
text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
if output.exists() and output.read_text()!=text: raise SystemExit("immutable AAR batch selection mismatch")
output.write_text(text)
PY
batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$batch_selection")"
train_arm() {
  local arm="$1" config="$2" data="$3" root="$4" target="$5" resume="$6"
  local args=("$PYTHON_BIN" "$FINETUNE" --config-name "$config" --checkpoint "$SOURCE_CHECKPOINT" --data-path "$data" --output-dir "$root" --adapt-epochs 25000 --max-steps "$target" --checkpoint-every 250 --recovery-keep 8 --wandb-mode "$WANDB_MODE" "global_batch_size=$batch" "++disable_compile=true" optimizer=muon lr=0.0001 muon_lr=0.002 muon_momentum=0.95 lr_warmup_steps=0 lr_min_ratio=1.0 save_optimizer_state=true seed=0)
  [[ "$resume" == 1 ]] && args+=(--resume)
  run "${args[@]}"
}
evaluate_arm() {
  local arm="$1" config="$2" root="$3" step="$4" view="$5" checkpoint="$6"
  local out="$root/eval_${view}_step_${step}"
  [[ -s "$out/step_$step/metrics.json" ]] && return
  [[ ! -e "$out" ]] || { echo "incomplete AAR eval namespace: $out" >&2; exit 1; }
  mkdir -p "$(dirname "$out")"
  run "$PYTHON_BIN" "$EVALUATOR" --config-name "$config" --checkpoint "$checkpoint" --output-dir "$out" --step "$step" "global_batch_size=$EVAL_BATCH" "data_paths=[$EASY_DATA]" "data_paths_test=[$EASY_DATA]" eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' "++disable_compile=true"
}

for arm in $ARMS; do
  root="$easy_root/arms/$arm"
  [[ -s "$root/training_state_step_250.pt" ]] || train_arm "$arm" "${EASY_CONFIG[$arm]}" "$EASY_DATA" "$root" 250 0
  [[ -s "$root/reports/finetune_report_step_250.json" ]] || { mkdir -p "$root/reports"; cp "$root/finetune_report.json" "$root/reports/finetune_report_step_250.json"; }
  evaluate_arm "$arm" "${EASY_CONFIG[$arm]}" "$root" 250 ema "$root/step_250"
  evaluate_arm "$arm" "${EASY_CONFIG[$arm]}" "$root" 250 live "$root/training_state_step_250.pt"
  [[ -s "$root/training_state_step_1000.pt" ]] || train_arm "$arm" "${EASY_CONFIG[$arm]}" "$EASY_DATA" "$root" 1000 1
  [[ -s "$root/reports/finetune_report_step_1000.json" ]] || { mkdir -p "$root/reports"; cp "$root/finetune_report.json" "$root/reports/finetune_report_step_1000.json"; }
  evaluate_arm "$arm" "${EASY_CONFIG[$arm]}" "$root" 1000 ema "$root/step_1000"
  evaluate_arm "$arm" "${EASY_CONFIG[$arm]}" "$root" 1000 live "$root/training_state_step_1000.pt"
done

telemetry_inputs=()
for arm in $ARMS; do telemetry_inputs+=(--input "$arm=$easy_root/arms/$arm/reports/finetune_report_step_1000.json"); done
"$PYTHON_BIN" "$TELEMETRY" "${telemetry_inputs[@]}" --output "$OUTPUT_ROOT/easy24_telemetry_step1000.json"
for view in live ema; do
  transition_args=()
  for arm in $ARMS; do
    [[ "$arm" == shared_edit ]] && continue
    transition_args+=(--candidate "$arm=$easy_root/arms/$arm/eval_${view}_step_1000/step_1000/predictions/all_preds.pt")
  done
  "$PYTHON_BIN" "$TRANSITIONS" \
    --control "$easy_root/arms/shared_edit/eval_${view}_step_1000/step_1000/predictions/all_preds.pt" \
    "${transition_args[@]}" \
    --output "$OUTPUT_ROOT/easy24_cell_transitions_${view}_step1000.json"
done

# A slower arm earns promotion only after shared+edit is extended, evaluated,
# and used as the quality reference at at least the slowest arm's measured
# wall-clock budget. Targets are rounded up to a recovery-checkpoint boundary
# so both live weights and optimizer state exist.
wall_plan="$OUTPUT_ROOT/wall_match_plan.json"
"$PYTHON_BIN" - "$easy_root/arms" "$wall_plan" "$ARMS" <<'PY'
import json, math, sys
from pathlib import Path
root, output = map(Path, sys.argv[1:3]); arms=sys.argv[3].split()
def seconds(arm):
 return sum(float(json.loads((root/arm/"reports"/f"finetune_report_step_{s}.json").read_text())["runtime_seconds"]["training_loop_including_interval_saves"]) for s in (250,1000))
control=seconds("shared_edit"); times={a:seconds(a) for a in arms}; slowest=max(times.values())
unrounded=1000*slowest/control
target=1000 if slowest <= 1.03*control else int(math.ceil(unrounded/250)*250)
payload={"schema_version":1,"control_seconds":control,"arm_seconds":times,
 "arm_to_control_wall_ratio":{a:times[a]/control for a in arms},
 "control_target_steps":target,"target_rounding_steps":250,
 "within_3pct":{a:times[a] <= 1.03*control for a in arms}}
text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
if output.exists() and output.read_text()!=text: raise SystemExit("immutable AAR wall-match plan mismatch")
output.write_text(text)
PY
wall_target="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["control_target_steps"])' "$wall_plan")"
if (( wall_target > 1000 )); then
  control_root="$easy_root/arms/shared_edit"
  [[ -s "$control_root/training_state_step_${wall_target}.pt" ]] || \
    train_arm shared_edit "${EASY_CONFIG[shared_edit]}" "$EASY_DATA" \
      "$control_root" "$wall_target" 1
  [[ -s "$control_root/reports/finetune_report_step_${wall_target}.json" ]] || \
    cp "$control_root/finetune_report.json" \
      "$control_root/reports/finetune_report_step_${wall_target}.json"
  evaluate_arm shared_edit "${EASY_CONFIG[shared_edit]}" "$control_root" \
    "$wall_target" ema "$control_root/step_${wall_target}"
  evaluate_arm shared_edit "${EASY_CONFIG[shared_edit]}" "$control_root" \
    "$wall_target" live "$control_root/training_state_step_${wall_target}.pt"
fi

wall_match="$OUTPUT_ROOT/wall_match.json"
"$PYTHON_BIN" - "$wall_plan" "$wall_match" \
  "$easy_root/arms/shared_edit" <<'PY'
import json, sys
from pathlib import Path
plan_path, output, root = map(Path, sys.argv[1:])
x=json.loads(plan_path.read_text()); step=int(x["control_target_steps"])
required=(
 root/f"training_state_step_{step}.pt",
 root/f"step_{step}",
 root/f"eval_live_step_{step}"/f"step_{step}"/"metrics.json",
 root/f"eval_ema_step_{step}"/f"step_{step}"/"metrics.json",
 root/f"eval_live_step_{step}"/f"step_{step}"/"evaluators"/"ARC"/"candidate_diagnostics.json",
 root/f"eval_ema_step_{step}"/f"step_{step}"/"evaluators"/"ARC"/"candidate_diagnostics.json",
)
x["control_reference_step"]=step
x["control_wall_match_completed"]=all(path.is_file() for path in required)
x["required_control_artifacts"]=[str(path) for path in required]
text=json.dumps(x,indent=2,sort_keys=True)+"\n"
if output.exists() and output.read_text()!=text: raise SystemExit("immutable AAR wall-match result mismatch")
output.write_text(text)
PY

# Preserve the example-matched 1,000-step table independently of the
# preregistered wall-matched promotion comparison.
raw_entries=()
for arm in $ARMS; do
  root="$easy_root/arms/$arm"
  for view in live ema; do
    raw_entries+=(--entry "$arm=$view=$root/eval_${view}_step_1000/step_1000/metrics.json=$root/eval_${view}_step_1000/step_1000/evaluators/ARC/candidate_diagnostics.json")
  done
done
raw_wall_args=()
while IFS= read -r item; do raw_wall_args+=(--wall-match "$item"); done < <(
  "$PYTHON_BIN" - "$wall_plan" "$ARMS" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1]))
for arm in sys.argv[2].split():
    print(f"{arm}={int(bool(payload['within_3pct'][arm]))}")
PY
)
"$PYTHON_BIN" "$SUMMARY" "${raw_entries[@]}" "${raw_wall_args[@]}" \
  --output "$OUTPUT_ROOT/easy24_summary_step1000.json"

entries=()
for arm in $ARMS; do
  root="$easy_root/arms/$arm"
  reference_step=1000
  [[ "$arm" == shared_edit ]] && reference_step="$wall_target"
  for view in live ema; do
    entries+=(--entry "$arm=$view=$root/eval_${view}_step_${reference_step}/step_${reference_step}/metrics.json=$root/eval_${view}_step_${reference_step}/step_${reference_step}/evaluators/ARC/candidate_diagnostics.json")
  done
done
wall_args=()
while IFS= read -r item; do wall_args+=(--wall-match "$item"); done < <(
  "$PYTHON_BIN" - "$wall_match" "$ARMS" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1])); completed=bool(payload.get("control_wall_match_completed"))
for arm in sys.argv[2].split():
    print(f"{arm}={int(bool(payload['within_3pct'][arm]) or completed)}")
PY
)
"$PYTHON_BIN" "$SUMMARY" "${entries[@]}" "${wall_args[@]}" --output "$OUTPUT_ROOT/easy24_summary_and_promotion.json"
promoted="$("$PYTHON_BIN" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["promotion_gate"]["promoted_arms"]))' "$OUTPUT_ROOT/easy24_summary_and_promotion.json")"
if [[ -z "$promoted" ]]; then touch "$OUTPUT_ROOT/COMPLETE_EASY_NEGATIVE" "$OUTPUT_ROOT/COMPLETE"; exit 0; fi

next_root="$OUTPUT_ROOT/next24_confirmation"
next_arms="shared_edit $promoted"
for arm in $next_arms; do
  root="$next_root/arms/$arm"
  [[ -s "$root/training_state_step_1000.pt" ]] || train_arm "$arm" "${NEXT_CONFIG[$arm]}" "$HARD_DATA" "$root" 1000 0
  for view in ema live; do
    checkpoint="$root/step_1000"; [[ "$view" == live ]] && checkpoint="$root/training_state_step_1000.pt"
    out="$root/eval_${view}_step_1000"; [[ -s "$out/step_1000/metrics.json" ]] && continue
    [[ ! -e "$out" ]] || { echo "incomplete next24 eval namespace: $out" >&2; exit 1; }; mkdir -p "$(dirname "$out")"
    run "$PYTHON_BIN" "$EVALUATOR" --config-name "${NEXT_CONFIG[$arm]}" --checkpoint "$checkpoint" --output-dir "$out" --step 1000 "global_batch_size=$EVAL_BATCH" "data_paths=[$HARD_DATA]" "data_paths_test=[$HARD_DATA]" eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' "++disable_compile=true"
  done
  [[ -s "$root/training_state_step_4000.pt" ]] || train_arm "$arm" "${NEXT_CONFIG[$arm]}" "$HARD_DATA" "$root" 4000 1
  # The disjoint confirmation evaluates both live and EMA at both milestones.
  for view in ema live; do
    checkpoint="$root/step_4000"; [[ "$view" == live ]] && checkpoint="$root/training_state_step_4000.pt"
    out="$root/eval_${view}_step_4000"; [[ -s "$out/step_4000/metrics.json" ]] && continue
    [[ ! -e "$out" ]] || { echo "incomplete next24 eval namespace: $out" >&2; exit 1; }; mkdir -p "$(dirname "$out")"
    run "$PYTHON_BIN" "$EVALUATOR" --config-name "${NEXT_CONFIG[$arm]}" --checkpoint "$checkpoint" --output-dir "$out" --step 4000 "global_batch_size=$EVAL_BATCH" "data_paths=[$HARD_DATA]" "data_paths_test=[$HARD_DATA]" eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' "++disable_compile=true"
  done
done

next_telemetry=()
for arm in $next_arms; do
  next_telemetry+=(--input "$arm=$next_root/arms/$arm/finetune_report.json")
done
"$PYTHON_BIN" "$TELEMETRY" "${next_telemetry[@]}" \
  --output "$OUTPUT_ROOT/next24_telemetry_step4000.json"

for step in 1000 4000; do
  next_entries=()
  next_wall_args=()
  for arm in $next_arms; do
    root="$next_root/arms/$arm"
    next_wall_args+=(--wall-match "$arm=1")
    for view in live ema; do
      next_entries+=(--entry "$arm=$view=$root/eval_${view}_step_${step}/step_${step}/metrics.json=$root/eval_${view}_step_${step}/step_${step}/evaluators/ARC/candidate_diagnostics.json")
    done
  done
  "$PYTHON_BIN" "$SUMMARY" "${next_entries[@]}" "${next_wall_args[@]}" \
    --output "$OUTPUT_ROOT/next24_summary_step${step}.json"
  for view in live ema; do
    next_transition_args=()
    for arm in $promoted; do
      next_transition_args+=(--candidate "$arm=$next_root/arms/$arm/eval_${view}_step_${step}/step_${step}/predictions/all_preds.pt")
    done
    "$PYTHON_BIN" "$TRANSITIONS" \
      --control "$next_root/arms/shared_edit/eval_${view}_step_${step}/step_${step}/predictions/all_preds.pt" \
      "${next_transition_args[@]}" \
      --output "$OUTPUT_ROOT/next24_cell_transitions_${view}_step${step}.json"
  done
done
touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] AAR program complete"
