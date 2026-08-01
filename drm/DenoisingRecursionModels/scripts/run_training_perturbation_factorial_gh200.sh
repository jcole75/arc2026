#!/usr/bin/env bash
set -euo pipefail

# Training-time perturbation program for the strongest dense shared+edit model.
# 1) screen three recurrent-weight noise scales at 250 steps on easy24;
# 2) compare clean, state-noise, selected weight-noise, and their combination
#    through exact-resume 1k/4k live+EMA evaluations;
# 3) promote a real winner to disjoint next24 1k/4k confirmation.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"
SOURCE_CHECKPOINT="${DRM_PERTURB_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_PERTURB_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
EASY_DATA="${DRM_PERTURB_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_PERTURB_HARD_DATA:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
OUTPUT_ROOT="${DRM_PERTURB_OUTPUT_ROOT:-$REMOTE_BASE/runs/training_perturbation_factorial_w1024_20260731}"
SPEED_BATCHES="${DRM_PERTURB_SPEED_BATCHES:-128 160 192}"
EVAL_BATCH="${DRM_PERTURB_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_PERTURB_WANDB_MODE:-online}"
SCREEN_ARMS="deep_shared_edit deep_shared_edit_train_weight003 deep_shared_edit_train_weight010 deep_shared_edit_train_weight030"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

config_for_arm() {
  case "$1" in
    deep_shared_edit) echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_noise010) echo cfg_local_arc1_easy_support_w1024_c4_train_noise010_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_weight003) echo cfg_local_arc1_easy_support_w1024_c4_train_weight_noise003_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_weight010) echo cfg_local_arc1_easy_support_w1024_c4_train_weight_noise010_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_weight030) echo cfg_local_arc1_easy_support_w1024_c4_train_weight_noise030_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_state010_weight003) echo cfg_local_arc1_easy_support_w1024_c4_train_state010_weight003_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_state010_weight010) echo cfg_local_arc1_easy_support_w1024_c4_train_state010_weight010_edit_observed_only_halt_detached_eval ;;
    deep_shared_edit_train_state010_weight030) echo cfg_local_arc1_easy_support_w1024_c4_train_state010_weight030_edit_observed_only_halt_detached_eval ;;
    *) echo "unknown perturbation arm: $1" >&2; return 2 ;;
  esac
}

preflight() {
  for required in "$PYTHON_BIN" "$HARNESS" "$SOURCE_CHECKPOINT" \
    "$EASY_DATA/train/dataset.json" "$HARD_DATA/train/dataset.json"; do
    [[ -e "$required" ]] || { echo "missing perturbation dependency: $required" >&2; exit 1; }
  done
  [[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
    echo "perturbation source checkpoint SHA mismatch" >&2
    exit 1
  }
  "$PYTHON_BIN" - "$ROOT_DIR" <<'PY'
from pathlib import Path
import sys
from hydra import compose, initialize_config_dir

root = Path(sys.argv[1])
expected = {
    "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval": (0.0, 0.0),
    "cfg_local_arc1_easy_support_w1024_c4_train_noise010_edit_observed_only_halt_detached_eval": (0.1, 0.0),
    "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise003_edit_observed_only_halt_detached_eval": (0.0, 0.003),
    "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise010_edit_observed_only_halt_detached_eval": (0.0, 0.01),
    "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise030_edit_observed_only_halt_detached_eval": (0.0, 0.03),
    "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight003_edit_observed_only_halt_detached_eval": (0.1, 0.003),
    "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight010_edit_observed_only_halt_detached_eval": (0.1, 0.01),
    "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight030_edit_observed_only_halt_detached_eval": (0.1, 0.03),
}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    for name, values in expected.items():
        arch = compose(config_name=name).arch
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3 and int(arch.L_cycles) == 4
        assert int(arch.L_layers) == 2
        assert bool(arch.dense_edit_logit_prior)
        assert str(arch.dense_edit_logit_prior_mode) == "observed_only_neutral"
        assert float(arch.training_scratchpad_noise_std) == values[0]
        assert float(arch.training_recurrent_weight_noise_relative_std) == values[1]
        assert float(arch.inference_scratchpad_noise_std) == 0.0
        assert int(arch.training_recurrent_weight_noise_anneal_start_step) == 3000
        assert int(arch.training_recurrent_weight_noise_anneal_end_step) == 4000
        assert int(arch.H_cycles) * (int(arch.L_cycles) + 1) * int(arch.L_layers) == 30
print("verified perturbation configs and 30-call compute contract")
PY
}

preflight
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[dry-run] perturbation program preflight complete; no artifacts or GPU work"
  exit 0
fi

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON_BIN" - "$OUTPUT_ROOT/program_manifest.json" "$ROOT_DIR" \
  "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" "$EASY_DATA" "$HARD_DATA" \
  "${BASH_SOURCE[0]}" <<'PY'
import hashlib, json
from pathlib import Path
import sys

output, root, checkpoint, checkpoint_sha, easy, hard, runner = sys.argv[1:]
root = Path(root)
paths = [
    Path(runner), root / "models/layers.py",
    root / "models/recursive_reasoning/rm.py", root / "pretrain.py",
    root / "scripts/run_clockfilm_memory_architecture_screen.sh",
]
payload = {
    "schema_version": 1,
    "purpose": "training-time recurrent state/weight perturbation factorial",
    "source_checkpoint": checkpoint,
    "source_checkpoint_sha256": checkpoint_sha,
    "easy_data": easy,
    "hard_data": hard,
    "weight_scale_screen": [0.003, 0.01, 0.03],
    "state_sigma": 0.1,
    "weight_schedule": {"warmup": 100, "anneal_start": 3000, "anneal_end": 4000},
    "calls_per_core": 30,
    "code_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
path = Path(output)
if path.exists() and path.read_text() != text:
    raise SystemExit("immutable perturbation manifest mismatch")
path.write_text(text)
PY

common_env=(
  "ROOT_DIR=$ROOT_DIR" "PYTHON_BIN=$PYTHON_BIN"
  "DRM_MEMORY_DENSE_SOURCE_CHECKPOINT=$SOURCE_CHECKPOINT"
  "DRM_MEMORY_DENSE_SOURCE_SHA256=$SOURCE_SHA256"
  "DRM_MEMORY_OUTPUT_ROOT=$OUTPUT_ROOT"
  "DRM_OPTIMIZER=muon" "DRM_BASE_LR=0.0001" "DRM_MUON_LR=0.002"
  "DRM_MUON_MOMENTUM=0.95" "DRM_SEED=0"
)

env "${common_env[@]}" \
  "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_ARMS=$SCREEN_ARMS" \
  "DRM_MEMORY_BATCHES=$SPEED_BATCHES" "DRM_MEMORY_SPEED_TAG=gh200_v1" \
  "DRM_MEMORY_SPEED_WARMUP_STEPS=10" "DRM_MEMORY_SPEED_STEPS=25" \
  "DRM_MEMORY_SPEED_TIMEOUT=2400" "DRM_MEMORY_SPEED_WANDB_MODE=disabled" \
  "$HARNESS" speed

"$PYTHON_BIN" - "$OUTPUT_ROOT/speed/gh200_v1/summary.tsv" \
  "$OUTPUT_ROOT/batch_selection.json" "$SCREEN_ARMS" <<'PY'
import csv, json
from pathlib import Path
import sys

summary, output = map(Path, sys.argv[1:3])
arms = sys.argv[3].split()
rows = list(csv.DictReader(summary.open(), delimiter="\t"))
safe = {(r["arm"], int(r["batch"])): float(r["examples_per_second"]) for r in rows if r["status"] == "ok" and float(r["headroom_fraction"]) >= 0.10}
common = sorted(b for b in {b for _a, b in safe} if all((a, b) in safe for a in arms))
if not common:
    raise SystemExit("no common perturbation batch with >=10% headroom")
peaks = {a: max(safe[a, b] for b in common) for a in arms}
near = [b for b in common if all(safe[a, b] >= 0.97 * peaks[a] for a in arms)]
selected = max(near) if near else max(common, key=lambda b: (min(safe[a, b] / peaks[a] for a in arms), b))
payload = {"schema_version": 1, "selected_batch": selected, "common_safe_batches": common, "within_three_percent_batches": near, "selected_examples_per_second": {a: safe[a, selected] for a in arms}}
Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$OUTPUT_ROOT/batch_selection.json")"

env "${common_env[@]}" \
  "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_ARMS=$SCREEN_ARMS" \
  "DRM_MEMORY_EXPERIMENT_ID=easy24_weight_scale_b${batch}_seed0_v1" \
  "DRM_MEMORY_MECHANICS_BATCH=$batch" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
  "DRM_MEMORY_STAGE1_STEPS=250" "DRM_MEMORY_STAGE2_STEPS=1000" \
  "DRM_MEMORY_ADAPT_EPOCHS=15000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
  "DRM_MEMORY_RECOVERY_KEEP=3" "DRM_MEMORY_RUN_EVAL=1" \
  "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" \
  "$HARNESS" mechanics250

"$PYTHON_BIN" - "$OUTPUT_ROOT/mechanics/easy24_weight_scale_b${batch}_seed0_v1/summary.json" \
  "$OUTPUT_ROOT/scale_selection.json" <<'PY'
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_text())
weights = [r for r in rows if r.get("weight_view") == "live" and r.get("step") == 250 and "train_weight" in r.get("arm", "")]
if len(weights) != 3:
    raise SystemExit(f"expected three live weight-scale rows, got {len(weights)}")
ranked = sorted(weights, key=lambda r: (-(r["pass_at_1"] + r["pass_at_2"] + r["pass_at_32"]), -r["accuracy"], r["lm_loss"], r["arm"]))
selected = ranked[0]["arm"]
suffix = selected.rsplit("weight", 1)[1]
payload = {"schema_version": 1, "ranking": "live pass-sum, accuracy, loss", "selected_weight_arm": selected, "selected_suffix": suffix, "rows": ranked}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

suffix="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_suffix"])' "$OUTPUT_ROOT/scale_selection.json")"
weight_arm="deep_shared_edit_train_weight${suffix}"
combined_arm="deep_shared_edit_train_state010_weight${suffix}"
FINAL_ARMS="deep_shared_edit deep_shared_edit_train_noise010 $weight_arm $combined_arm"

for phase in mechanics250 pilot1000; do
  env "${common_env[@]}" \
    "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_ARMS=$FINAL_ARMS" \
    "DRM_MEMORY_EXPERIMENT_ID=easy24_factorial_b${batch}_seed0_v1" \
    "DRM_MEMORY_MECHANICS_BATCH=$batch" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=1000" "DRM_MEMORY_STAGE2_STEPS=4000" \
    "DRM_MEMORY_ADAPT_EPOCHS=25000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" \
    "$HARNESS" "$phase"
done

"$PYTHON_BIN" - "$OUTPUT_ROOT/mechanics/easy24_factorial_b${batch}_seed0_v1/summary.json" \
  "$OUTPUT_ROOT/factorial_promotion.json" "$FINAL_ARMS" <<'PY'
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_text())
arms = sys.argv[3].split()
selected = [r for r in rows if r.get("step") == 4000 and r.get("weight_view") in {"live", "ema"}]
by_arm = {a: [r for r in selected if r["arm"] == a] for a in arms}
if any(len(v) != 2 for v in by_arm.values()):
    raise SystemExit("factorial promotion requires live+EMA step-4000 rows")
def aggregate(a):
    rs = by_arm[a]
    return {
        "arm": a,
        "pass_sum": sum(r["pass_at_1"] + r["pass_at_2"] + r["pass_at_32"] for r in rs),
        "mean_accuracy": sum(r["accuracy"] for r in rs) / 2,
        "mean_loss": sum(r["lm_loss"] for r in rs) / 2,
        "rows": rs,
    }
control = aggregate(arms[0])
candidates = sorted((aggregate(a) for a in arms[1:]), key=lambda r: (-r["pass_sum"], -r["mean_accuracy"], r["mean_loss"], r["arm"]))
winner = candidates[0]
promoted = winner["pass_sum"] > control["pass_sum"] or (winner["pass_sum"] == control["pass_sum"] and (winner["mean_accuracy"] >= control["mean_accuracy"] + 0.003 or winner["mean_loss"] <= control["mean_loss"] - 0.03))
payload = {"schema_version": 1, "gate": "aggregate live+EMA pass-sum improves, or ties with accuracy +.003 or loss -.03", "control": control, "candidates": candidates, "winner": winner["arm"], "promoted": promoted}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

promoted="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promoted"]))' "$OUTPUT_ROOT/factorial_promotion.json")"
if [[ "$promoted" == 1 ]]; then
  winner="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$OUTPUT_ROOT/factorial_promotion.json")"
  HARD_ARMS="deep_shared_edit $winner"
  for phase in mechanics250 pilot1000; do
    env "${common_env[@]}" \
      "DRM_MEMORY_DATA_PATH=$HARD_DATA" "DRM_MEMORY_ARMS=$HARD_ARMS" \
      "DRM_MEMORY_EXPERIMENT_ID=next24_confirm_b${batch}_seed0_v1" \
      "DRM_MEMORY_MECHANICS_BATCH=$batch" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
      "DRM_MEMORY_STAGE1_STEPS=1000" "DRM_MEMORY_STAGE2_STEPS=4000" \
      "DRM_MEMORY_ADAPT_EPOCHS=25000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
      "DRM_MEMORY_RECOVERY_KEEP=6" "DRM_MEMORY_RUN_EVAL=1" \
      "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" \
      "$HARNESS" "$phase"
  done
else
  echo "[perturbation] no factorial arm passed the harder-set promotion gate"
fi

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] training perturbation factorial complete"
