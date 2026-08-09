#!/usr/bin/env bash
set -euo pipefail

# Bounded dense-recurrence program, deliberately sequenced after the current
# recurrence grammar run:
#   R0: posthoc reversive same-vs-forward-only evaluation (no training)
#   R1: literal forward->reverse-pair easy24 screen
#   N0/P0: state-noise and fixed-parameter-noise candidate pools on the
#           completed shared+edit checkpoint
#   R2: disjoint next24 F/R confirmation only after the preregistered R1 gate
#   N1: selected state-noise confirmation on next24 (and F/R only if promoted)
#
# It never edits an existing checkpoint or experiment namespace.  A stopped
# R1 gate is a valid COMPLETE result: downstream width-1280 can then continue.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"
EVALUATOR="$ROOT_DIR/evaluate_checkpoint.py"
POOLER="$ROOT_DIR/scripts/summarize_pooled_arc_candidates.py"

SOURCE_CHECKPOINT="${DRM_REVERSE_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_REVERSE_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
GRAMMAR_ROOT="${DRM_GRAMMAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/recurrence_grammar_next24_w1024_20260730}"
CYCLIC_ROOT="${DRM_CYCLIC_OUTPUT_ROOT:-$REMOTE_BASE/runs/cyclic_single_layer_w1024_arc1easy24_20260730}"
OUTPUT_ROOT="${DRM_REVERSE_OUTPUT_ROOT:-$REMOTE_BASE/runs/reverse_noise_w1024_arc1_20260730}"
EASY_DATA="${DRM_REVERSE_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_REVERSE_HARD_DATA:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
SPEED_BATCHES="${DRM_REVERSE_SPEED_BATCHES:-96 128 160 192}"
EVAL_BATCH="${DRM_REVERSE_EVAL_BATCH:-256}"
EVAL_SEEDS="${DRM_REVERSE_EVAL_SEEDS:-1000 1001 1002 1003}"
STATE_SIGMAS="${DRM_REVERSE_STATE_SIGMAS:-0 0.05 0.1 0.2 0.4}"
PARAMETER_SIGMAS="${DRM_REVERSE_PARAMETER_SIGMAS:-0 0.0001 0.0003 0.001}"
WANDB_MODE="${DRM_REVERSE_WANDB_MODE:-online}"
PASS_SUM_GAIN_TASKS="${DRM_REVERSE_PASS_SUM_GAIN_TASKS:-2}"
EASY_TASK_COUNT="${DRM_REVERSE_EASY_TASK_COUNT:-24}"

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

for path in "$PYTHON_BIN" "$HARNESS" "$EVALUATOR" "$POOLER" "$SOURCE_CHECKPOINT" \
  "$EASY_DATA/train/dataset.json" "$HARD_DATA/train/dataset.json"; do
  [[ -e "$path" ]] || { echo "missing reverse/noise dependency: $path" >&2; exit 1; }
done
SOURCE_ACTUAL_SHA256="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
[[ "$SOURCE_ACTUAL_SHA256" == "$SOURCE_SHA256" ]] || {
  echo "reverse/noise source SHA-256 mismatch" >&2; exit 1;
}

read_selected_batch() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_batch"])
PY
}

eval_one() {
  local config_name="$1" checkpoint="$2" step="$3" data_path="$4" output_dir="$5" seed="$6" state_sigma="$7" parameter_sigma="$8"
  if [[ -s "$output_dir/step_$step/metrics.json" ]]; then
    echo "[eval] reuse $output_dir"
    return
  fi
  [[ ! -e "$output_dir" ]] || { echo "refusing incomplete eval namespace: $output_dir" >&2; exit 1; }
  mkdir -p "$(dirname "$output_dir")"
  "$PYTHON_BIN" "$EVALUATOR" \
    --config-name "$config_name" \
    --checkpoint "$checkpoint" \
    --output-dir "$output_dir" \
    --step "$step" \
    --parameter-noise-relative-std "$parameter_sigma" \
    --parameter-noise-seed "$seed" \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$data_path]" "data_paths_test=[$data_path]" \
    "eval_seed=$seed" \
    "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
    "arch.inference_scratchpad_noise_std=$state_sigma" \
    "++disable_compile=true" \
    >"$output_dir.log" 2>&1
}

pool_condition() {
  local root="$1" output="$2" inputs=() seed
  for seed in $EVAL_SEEDS; do
    inputs+=(--input "seed_${seed}=$root/seed_$seed/step_4000/evaluators/ARC/candidate_diagnostics.json")
  done
  "$PYTHON_BIN" "$POOLER" "${inputs[@]}" --output "$output"
}

write_selection() {
  local pool_root="$1" output="$2"
  "$PYTHON_BIN" - "$pool_root" "$output" "$STATE_SIGMAS" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
output = Path(sys.argv[2])
values = sys.argv[3]
sigmas = values.split()
rows = []
for sigma in sigmas:
    payload = json.loads((root / f"state_{sigma}" / "pooled.json").read_text())
    metrics = payload["pass_metrics"]
    rows.append({
        "sigma": float(sigma),
        "text": sigma,
        "vote_p1": metrics["vote"]["pass@1"],
        "vote_p2": metrics["vote"]["pass@2"],
        "oracle_p32": metrics["oracle"]["pass@32"],
    })
baseline = next(row for row in rows if row["sigma"] == 0.0)
for row in rows:
    row["preserves_vote_p1"] = row["vote_p1"] >= baseline["vote_p1"]
    row["preserves_vote_p2"] = row["vote_p2"] >= baseline["vote_p2"]
    row["improves_oracle_p32"] = row["oracle_p32"] > baseline["oracle_p32"]
    row["eligible"] = (
        row["sigma"] == 0.0
        or (
            row["preserves_vote_p1"]
            and row["preserves_vote_p2"]
            and row["improves_oracle_p32"]
        )
    )
eligible = [row for row in rows if row["eligible"]]
selected = max(
    eligible,
    key=lambda row: (row["oracle_p32"], row["vote_p1"] + row["vote_p2"], -row["sigma"]),
)
payload = {
    "schema_version": 1,
    "selection": (
        "a nonzero state sigma must preserve vote pass@1 and vote pass@2 "
        "individually while strictly improving oracle pass@32; the zero-noise "
        "baseline is always eligible"
    ),
    "baseline": baseline,
    "rows": rows,
    "selected_state_sigma": selected["text"],
    "state_noise_promoted": selected["sigma"] != 0.0,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY
}

write_program_manifest() {
  local manifest="$OUTPUT_ROOT/program_manifest.json"
  "$PYTHON_BIN" - "$manifest" \
    "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" "$SOURCE_ACTUAL_SHA256" \
    "$EASY_DATA" "$HARD_DATA" "$EVAL_SEEDS" "$STATE_SIGMAS" "$PARAMETER_SIGMAS" \
    "$GRAMMAR_ROOT" "$CYCLIC_ROOT" "$grammar_batch" "$cyclic_batch" "$r1_speed_batches" \
    "$shared_summary" "$reversive_checkpoint" \
    "$shared_easy_checkpoint" "$shared_next_checkpoint" \
    "${BASH_SOURCE[0]}" "$ROOT_DIR/models/recursive_reasoning/rm.py" \
    "$ROOT_DIR/models/inference_perturbations.py" \
    "$EVALUATOR" "$POOLER" "$HARNESS" "$EVAL_BATCH" "$SPEED_BATCHES" \
    "$PASS_SUM_GAIN_TASKS" "$EASY_TASK_COUNT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

(
    manifest_path, source_checkpoint, source_expected_sha, source_actual_sha,
    easy_data, hard_data, eval_seeds, state_sigmas, parameter_sigmas,
    grammar_root, cyclic_root, grammar_batch, cyclic_batch, r1_speed_batches,
    shared_summary, reversive_checkpoint, shared_easy_checkpoint,
    shared_next_checkpoint, runner, model, parameter_perturbations, evaluator,
    pooler, harness, eval_batch, speed_batches, pass_sum_gain_tasks,
    easy_task_count,
) = sys.argv[1:]

def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

pass_sum_gain_tasks = int(pass_sum_gain_tasks)
easy_task_count = int(easy_task_count)
payload = {
    "schema_version": 1,
    "purpose": "literal forward-reverse recurrence and inference-noise program",
    "source": {
        "checkpoint": source_checkpoint,
        "expected_sha256": source_expected_sha,
        "actual_sha256": source_actual_sha,
    },
    "data_roots": {"easy24": easy_data, "next24": hard_data},
    "evaluation": {
        "global_batch_size": int(eval_batch),
        "requested_speed_sweep_batches": [int(value) for value in speed_batches.split()],
        "seeds": [int(seed) for seed in eval_seeds.split()],
        "state_noise_sigmas": [float(value) for value in state_sigmas.split()],
        "parameter_noise_sigmas": [float(value) for value in parameter_sigmas.split()],
    },
    "checkpoint_roots": {
        "grammar_run": grammar_root,
        "cyclic_run": cyclic_root,
        "grammar_selected_batch": int(grammar_batch),
        "cyclic_selected_batch": int(cyclic_batch),
        "cyclic_shared_edit_live_summary": shared_summary,
        "grammar_reversive_easy_step1000": reversive_checkpoint,
        "cyclic_shared_edit_easy_step4000": shared_easy_checkpoint,
        "grammar_shared_edit_next_step4000": shared_next_checkpoint,
    },
    "arm_config_mappings": {
        "r0_reversive_posthoc": {
            "same": "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_halt_detached_eval",
            "forward_only": "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_forward_only_halt_detached_eval",
        },
        "r1_easy24": {
            "historical_shared_edit_reference_batch": int(cyclic_batch),
            "r1_speed_sweep_batches": [int(value) for value in r1_speed_batches.split()],
            "selection": "force the historical cyclic shared+edit batch after all new R1 arms prove >=10% headroom at that exact batch",
            "forward_reverse_pair": "cfg_local_arc1_easy_support_w1024_c2_forward_reverse_pair_halt_detached_eval",
            "forward_reverse_pair_edit": "cfg_local_arc1_easy_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval",
        },
        "n0_p0_easy24": {
            "shared_edit": "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval",
        },
        "r2_next24": {
            "forward_reverse_pair_edit": "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval",
            "forward_only_18_calls": "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_forward18_halt_detached_eval",
            "forward_only_30_calls": "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_forward30_halt_detached_eval",
        },
        "n1_next24": {
            "shared_edit": "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_halt_detached_eval",
            "forward_reverse_pair_edit": "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval",
        },
    },
    "physical_layer_application_semantics": {
        "r0_reversive_same_and_forward_only": "2 stored layers x 4 THINK plus WRITE = 30 applications/core in both policies",
        "forward_reverse_pair_train_or_same_eval": "2 layers x 2 forward-reverse pairs plus WRITE = 30 applications/core",
        "forward_reverse_pair_forward_only_18": "2 layers x 2 forward-only THINK passes plus WRITE = 18 applications/core",
        "forward_reverse_pair_forward_only_30": "2 layers x 4 forward-only THINK passes plus WRITE = 30 applications/core",
    },
    "r1_gate": {
        "requires": "no live pass@1 or pass@2 regression and two of three auxiliary criteria",
        "pass_sum_gain": {
            "tasks": pass_sum_gain_tasks,
            "denominator_tasks": easy_task_count,
            "fraction": pass_sum_gain_tasks / easy_task_count,
        },
        "accuracy_gain": 0.005,
        "lm_loss_reduction": 0.05,
    },
    "code_sha256": {
        "runner": sha256(runner),
        "model": sha256(model),
        "parameter_perturbations": sha256(parameter_perturbations),
        "evaluator": sha256(evaluator),
        "pooler": sha256(pooler),
        "harness": sha256(harness),
    },
}
path = Path(manifest_path)
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if path.exists() and path.read_text(encoding="utf-8") != text:
    raise SystemExit(f"immutable program manifest mismatch: {path}")
path.write_text(text, encoding="utf-8")
print(f"[protocol] program manifest={path}")
PY
}

# R0: exact-30-call policy comparison on an existing reversive checkpoint.
grammar_batch="$(read_selected_batch "$GRAMMAR_ROOT/batch_selection.json")"
grammar_easy_id="arc1easy24_b${grammar_batch}_seed0_grammar_v1"
reversive_checkpoint="${DRM_REVERSE_R0_CHECKPOINT:-$GRAMMAR_ROOT/easy24_screen/mechanics/$grammar_easy_id/reversive_pairs_edit/step_1000}"
cyclic_batch="$(read_selected_batch "$CYCLIC_ROOT/batch_selection.json")"
shared_easy_checkpoint="${DRM_REVERSE_NOISE_CHECKPOINT:-$CYCLIC_ROOT/mechanics/arc1easy24_b${cyclic_batch}_seed0_v1/deep_shared_edit/step_4000}"
shared_next_checkpoint="${DRM_REVERSE_SHARED_NEXT_CHECKPOINT:-$GRAMMAR_ROOT/next24_confirmation/mechanics/arc1next24_b${grammar_batch}_seed0_grammar_v1/next_deep_shared_edit/step_4000}"
shared_summary="${DRM_REVERSE_SHARED_EASY_SUMMARY:-$CYCLIC_ROOT/mechanics/arc1easy24_b${cyclic_batch}_seed0_v1/summary.tsv}"
for path in \
  "$reversive_checkpoint" \
  "$shared_easy_checkpoint" \
  "$shared_next_checkpoint" \
  "$shared_summary"; do
  [[ -s "$path" ]] || {
    echo "missing completed predecessor artifact: $path" >&2
    exit 1
  }
done
r1_speed_batches="$SPEED_BATCHES"
case " $r1_speed_batches " in
  *" $cyclic_batch "*) ;;
  *) r1_speed_batches+=" $cyclic_batch" ;;
esac
write_program_manifest
r0_root="$OUTPUT_ROOT/r0_reversive_posthoc"
eval_one "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_halt_detached_eval" "$reversive_checkpoint" 1000 "$EASY_DATA" "$r0_root/same" 1000 0 0
eval_one "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_forward_only_halt_detached_eval" "$reversive_checkpoint" 1000 "$EASY_DATA" "$r0_root/forward_only" 1000 0 0
# The explicit override keeps the c4 recurrence count and hence exactly 30
# applications/core in both R0 policies.
if [[ ! -s "$r0_root/forward_only/step_1000/metrics.json" ]]; then
  echo "R0 forward-only evaluation did not complete" >&2; exit 1
fi
"$PYTHON_BIN" - \
  "$r0_root/same/step_1000/metrics.json" \
  "$r0_root/forward_only/step_1000/metrics.json" \
  "$r0_root/summary.json" <<'PY'
import json
from pathlib import Path
import sys

same_path, forward_path, output_path = map(Path, sys.argv[1:])

def compact(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    return {
        "accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "pass_at_1": metrics["ARC/pass@1"],
        "pass_at_2": metrics["ARC/pass@2"],
        "pass_at_32": metrics["ARC/pass@32"],
        "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
        "metrics_path": str(path),
    }

payload = {
    "schema_version": 1,
    "comparison": (
        "same reversive vs forward-only inference; "
        "30 layer applications/core each"
    ),
    "same_reversive": compact(same_path),
    "forward_only": compact(forward_path),
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output_path.exists() and output_path.read_text(encoding="utf-8") != text:
    raise SystemExit(f"immutable R0 summary mismatch: {output_path}")
output_path.write_text(text, encoding="utf-8")
PY

# R1: literal forward->reverse architecture, training only the novel arms.
r1_root="$OUTPUT_ROOT/r1_easy24"
r1_arms="forward_reverse_pair forward_reverse_pair_edit"
common_env=(
  "ROOT_DIR=$ROOT_DIR" "PYTHON_BIN=$PYTHON_BIN"
  "DRM_MEMORY_DENSE_SOURCE_CHECKPOINT=$SOURCE_CHECKPOINT"
  "DRM_MEMORY_DENSE_SOURCE_SHA256=$SOURCE_SHA256"
  "DRM_OPTIMIZER=muon" "DRM_BASE_LR=0.0001" "DRM_MUON_LR=0.002"
  "DRM_MUON_MOMENTUM=0.95" "DRM_SEED=0"
)
env "${common_env[@]}" "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_OUTPUT_ROOT=$r1_root" \
  "DRM_MEMORY_ARMS=$r1_arms" "DRM_MEMORY_BATCHES=$r1_speed_batches" \
  "DRM_MEMORY_SPEED_TAG=gh200_v1" "DRM_MEMORY_SPEED_WARMUP_STEPS=10" \
  "DRM_MEMORY_SPEED_STEPS=25" "DRM_MEMORY_SPEED_TIMEOUT=2400" \
  "DRM_MEMORY_SPEED_WANDB_MODE=disabled" "$HARNESS" speed
r1_selection="$("$PYTHON_BIN" - "$r1_root/speed/gh200_v1/summary.tsv" "$r1_arms" "$cyclic_batch" <<'PY'
import csv, json, sys
rows=list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
arms=sys.argv[2].split(); reference_batch=int(sys.argv[3]); safe={}
for row in rows:
    if row['status']=='ok' and float(row['headroom_fraction']) >= .10:
        safe[row['arm'],int(row['batch'])]=float(row['examples_per_second'])
common=sorted({b for _a,b in safe if all((a,b) in safe for a in arms)})
missing=[a for a in arms if not any(name == a for name, _b in safe)]
if missing:
    raise SystemExit(
        "R1 common-safe-batch selection failed: no successful speed result with "
        f">=10% VRAM headroom for arm(s) {missing}; inspect {sys.argv[1]}"
    )
if not common:
    raise SystemExit(
        "R1 common-safe-batch selection failed: no batch was successful with "
        f">=10% VRAM headroom for every arm {arms}; inspect {sys.argv[1]}"
    )
if reference_batch not in common:
    raise SystemExit(
        "R1 common-safe-batch selection failed: historical cyclic shared+edit "
        f"reference batch {reference_batch} is not common safe (>=10% VRAM "
        f"headroom) for every new arm {arms}; common safe batches={common}; "
        f"inspect {sys.argv[1]}"
    )
selected=reference_batch
print(json.dumps({
    'selected_batch':selected,
    'historical_reference_batch':reference_batch,
    'selection':'forced historical cyclic shared+edit batch after common-safe validation',
    'selected_examples_per_second':{a:safe[a,selected] for a in arms},
},sort_keys=True))
PY
 )"
# Store and validate the selection before creating any training state.
"$PYTHON_BIN" - "$r1_root/batch_selection.json" "$r1_selection" <<'PY'
import json, sys
from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(sys.argv[2]); text=json.dumps(payload, indent=2, sort_keys=True)+'\n'
if path.exists() and path.read_text()!=text: raise SystemExit('immutable R1 batch selection mismatch')
path.write_text(text)
PY
r1_selected="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$r1_root/batch_selection.json")"
r1_id="arc1easy24_b${r1_selected}_seed0_forwardreverse_v1"
for phase in mechanics250 pilot1000; do
  env "${common_env[@]}" "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_OUTPUT_ROOT=$r1_root" \
    "DRM_MEMORY_ARMS=$r1_arms" "DRM_MEMORY_EXPERIMENT_ID=$r1_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$r1_selected" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=250" "DRM_MEMORY_STAGE2_STEPS=1000" \
    "DRM_MEMORY_ADAPT_EPOCHS=15000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" "$HARNESS" "$phase"
done

# Compare the novel literal pair against the completed shared+edit control.
promotion="$OUTPUT_ROOT/r1_promotion.json"
"$PYTHON_BIN" - "$shared_summary" "$r1_root/mechanics/$r1_id/summary.tsv" "$promotion" "$PASS_SUM_GAIN_TASKS" "$EASY_TASK_COUNT" <<'PY'
import csv, json, sys
from pathlib import Path
shared, candidate, output = map(Path, sys.argv[1:4])
gain_tasks, task_count = map(int, sys.argv[4:])
if task_count <= 0:
    raise SystemExit("R1 pass-sum denominator must be positive")
pass_sum_gain_fraction = gain_tasks / task_count
pass_sum_key = f'pass_sum_gain_at_least_{gain_tasks}_of_{task_count}_tasks'
def row(path, arm):
    rows=list(csv.DictReader(path.open(), delimiter='\t'))
    return next(r for r in rows if r['arm']==arm and int(r['step'])==1000 and r['weight_view']=='live')
a=row(shared,'deep_shared_edit'); b=row(candidate,'forward_reverse_pair_edit')
pa=lambda r: float(r['pass_at_1'])+float(r['pass_at_2'])+float(r['pass_at_32'])
checks={
 'no_pass1_or_pass2_regression': float(b['pass_at_1']) >= float(a['pass_at_1']) and float(b['pass_at_2']) >= float(a['pass_at_2']),
 pass_sum_key: pa(b) >= pa(a)+pass_sum_gain_fraction,
 'accuracy_gain_at_least_0_005': float(b['accuracy']) >= float(a['accuracy'])+.005,
 'loss_reduction_at_least_0_05': float(b['lm_loss']) <= float(a['lm_loss'])-.05,
}
promoted=checks['no_pass1_or_pass2_regression'] and sum(checks[key] for key in (pass_sum_key,'accuracy_gain_at_least_0_005','loss_reduction_at_least_0_05')) >= 2
payload={
 'schema_version':1,
 'gate': f'no pass@1/2 regression and two of pass-sum +{gain_tasks}/{task_count} tasks ({pass_sum_gain_fraction:.8f}), accuracy +.005, loss -.05',
 'pass_sum_gain_tasks': gain_tasks,
 'pass_sum_gain_denominator_tasks': task_count,
 'pass_sum_gain_fraction': pass_sum_gain_fraction,
 'shared_edit_live':a,
 'forward_reverse_edit_live':b,
 'checks':checks,
 'promoted':promoted,
}
text=json.dumps(payload,indent=2,sort_keys=True)+'\n'
if output.exists() and output.read_text()!=text: raise SystemExit('immutable R1 promotion mismatch')
output.write_text(text); print(text,end='')
PY

# N0 and P0: compute-matched K=4 candidate pools from the completed shared
# easy24 checkpoint.  Parameter noise is diagnostic-only and never auto-promotes.
noise_root="$OUTPUT_ROOT/n0_p0_easy24"
for sigma in $STATE_SIGMAS; do
  condition_root="$noise_root/state_$sigma"
  for seed in $EVAL_SEEDS; do
    eval_one "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval" "$shared_easy_checkpoint" 4000 "$EASY_DATA" "$condition_root/seed_$seed" "$seed" "$sigma" 0
  done
  pool_condition "$condition_root" "$condition_root/pooled.json"
done
write_selection "$noise_root" "$noise_root/state_selection.json"
for sigma in $PARAMETER_SIGMAS; do
  condition_root="$noise_root/parameter_$sigma"
  for seed in $EVAL_SEEDS; do
    eval_one "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval" "$shared_easy_checkpoint" 4000 "$EASY_DATA" "$condition_root/seed_$seed" "$seed" 0 "$sigma"
  done
  pool_condition "$condition_root" "$condition_root/pooled.json"
done
"$PYTHON_BIN" - \
  "$noise_root" "$noise_root/parameter_summary.json" \
  "$PARAMETER_SIGMAS" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
output = Path(sys.argv[2])
rows = []
for sigma in sys.argv[3].split():
    payload = json.loads(
        (root / f"parameter_{sigma}" / "pooled.json").read_text(
            encoding="utf-8"
        )
    )
    rows.append(
        {
            "relative_std": float(sigma),
            "text": sigma,
            "pass_metrics": payload["pass_metrics"],
            "trajectory_count": payload["trajectory_count"],
        }
    )
summary = {
    "schema_version": 1,
    "selection": "diagnostic only; parameter noise never auto-promotes",
    "rows": rows,
}
text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text(encoding="utf-8") != text:
    raise SystemExit(f"immutable parameter-noise summary mismatch: {output}")
output.write_text(text, encoding="utf-8")
PY

if [[ "$($PYTHON_BIN -c 'import json,sys; print("1" if json.load(open(sys.argv[1]))["promoted"] else "0")' "$promotion")" != 1 ]]; then
  touch "$OUTPUT_ROOT/COMPLETE_R1_NEGATIVE"
  touch "$OUTPUT_ROOT/COMPLETE"
  echo "[$(date -Is)] R1 gate negative; completed R0/R1/N0/P0 and stopped before next24"
  exit 0
fi

# R2: fresh disjoint next24 adaptation of the promoted F/R+edit architecture.
r2_root="$OUTPUT_ROOT/r2_next24"
r2_id="arc1next24_b${r1_selected}_seed0_forwardreverse_v1"
for phase in mechanics250 pilot1000; do
  env "${common_env[@]}" "DRM_MEMORY_DATA_PATH=$HARD_DATA" "DRM_MEMORY_OUTPUT_ROOT=$r2_root" \
    "DRM_MEMORY_ARMS=next_forward_reverse_pair_edit" "DRM_MEMORY_EXPERIMENT_ID=$r2_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$r1_selected" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=1000" "DRM_MEMORY_STAGE2_STEPS=4000" \
    "DRM_MEMORY_ADAPT_EPOCHS=25000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" "$HARNESS" "$phase"
done
r2_checkpoint="$r2_root/mechanics/$r2_id/next_forward_reverse_pair_edit/step_4000"
for policy in same forward18 forward30; do
  config="cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval"
  [[ "$policy" == forward18 ]] && config="cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_forward18_halt_detached_eval"
  [[ "$policy" == forward30 ]] && config="cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_forward30_halt_detached_eval"
  eval_one "$config" "$r2_checkpoint" 4000 "$HARD_DATA" "$r2_root/posthoc_$policy" 1000 0 0
done

# N1: selected state-noise versus zero-noise on held-out next24.  The F/R
# branch is present because R2 completed; no parameter-noise confirmation is
# authorized by this script.
selected_sigma="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_state_sigma"])' "$noise_root/state_selection.json")"
for model_name in shared_edit forward_reverse_edit; do
  checkpoint="$shared_next_checkpoint"
  config="cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_halt_detached_eval"
  [[ "$model_name" == forward_reverse_edit ]] && checkpoint="$r2_checkpoint" && config="cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval"
  n1_sigmas="0"
  [[ "$selected_sigma" == 0 ]] || n1_sigmas+=" $selected_sigma"
  for sigma in $n1_sigmas; do
    condition_root="$OUTPUT_ROOT/n1_next24/$model_name/state_$sigma"
    for seed in $EVAL_SEEDS; do
      eval_one "$config" "$checkpoint" 4000 "$HARD_DATA" "$condition_root/seed_$seed" "$seed" "$sigma" 0
    done
    pool_condition "$condition_root" "$condition_root/pooled.json"
  done
done

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] reverse/noise program complete"
