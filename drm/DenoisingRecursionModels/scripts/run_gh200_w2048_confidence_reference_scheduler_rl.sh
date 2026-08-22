#!/usr/bin/env bash
set -euo pipefail

# Conditional UPO-inspired scheduler fallback. Run only when the already
# preregistered uniform, RemeDi-prior, and latent-UPM scheduler families fail
# to beat deterministic confidence on ARC-2 holdout30 at AIRV-32/NFE-16.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_confidence_reference_scheduler_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
UNIFORM_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809"
REMEDI_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_scheduler_rl_20260810"
LATENT_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_latent_upm_scheduler_rl_20260810"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_confidence_reference_scheduler_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
STEPS=500
PROMPT_BATCH=4
GROUP_SIZE=8
LR=3e-5
BOUNDARY_REWARD_COEF=0.5
REFERENCE_TEMPERATURE=0.05
REFERENCE_BETA=0.0001
SEED=820091
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(100 250 500)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$UNIFORM_RUN/REVOCABLE_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for uniform-reference scheduler"
  sleep 60
done
while ! test -f "$REMEDI_RUN/REMEDI_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for RemeDi scheduler terminal marker"
  sleep 60
done
while ! test -f "$LATENT_RUN/LATENT_UPM_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for latent-UPM scheduler terminal marker"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$UNIFORM_RUN/summary.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

# The fallback is not another post-hoc arm. It activates only if none of the
# already queued learned scheduler families strictly improves the matched
# deterministic-confidence lexicographic exact-accuracy key.
"$PY" - "$UNIFORM_RUN" "$REMEDI_RUN" "$LATENT_RUN" "$RUN_ROOT" <<'PY_GATE'
import json
import sys
from pathlib import Path

uniform, remedi, latent, output = map(Path, sys.argv[1:])
base = json.loads((uniform / "summary.json").read_text())
confidence = next(
    row for row in base["selection"]["controls"] if row["mode"] == "confidence"
)

def key(row):
    return tuple(float(row[name]) for name in (
        "pass@2", "pass@1", "pass@5", "pass@10", "cell_accuracy"
    ))

candidates = [{"family": "uniform", **base["selection"]["winner"]}]
remedi_summary = remedi / "summary.json"
if remedi_summary.is_file():
    item = json.loads(remedi_summary.read_text())["airv32_selection"]
    if item.get("promote"):
        candidates.append({"family": "remedi", **item["best_residual"]})
latent_summary = latent / "summary.json"
if latent_summary.is_file():
    item = json.loads(latent_summary.read_text())["airv32_selection"]
    if item.get("promote"):
        candidates.append({"family": "latent_upm", **item["winner"]})

best = max(candidates, key=key)
trigger = key(best) <= key(confidence)
payload = {
    "gate": "run only if no prior learned scheduler strictly beats confidence",
    "confidence": confidence,
    "prior_learned_candidates": candidates,
    "best_prior_learned": best,
    "triggered": trigger,
}
(output / "conditional_gate.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(payload, indent=2, sort_keys=True))
PY_GATE

TRIGGER="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["triggered"]))' "$RUN_ROOT/conditional_gate.json")"
if test "$TRIGGER" -ne 1; then
  touch "$RUN_ROOT/CONFIDENCE_REFERENCE_SCHEDULER_SKIPPED" \
    "$RUN_ROOT/CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE"
  echo "[$(date -Is)] confidence-reference fallback not needed"
  exit 0
fi

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_revocable_scheduler_training.py
  "$PY" -m pytest -q tests/test_drm_rl.py -k scheduler
  "$PY" -m py_compile train_revocable_scheduler.py evaluate_checkpoint.py \
    models/drm_rl.py
  bash -n scripts/run_gh200_w2048_confidence_reference_scheduler_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as stream:
    for chunk in iter(lambda: stream.read(16 << 20), b""):
        h.update(chunk)
print(h.hexdigest())
PY_SHA
)"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper_inspiration=UPO arXiv:2510.05725
adaptation=revocable fixed-quota Plackett-Luce scheduler around frozen DRM
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
evaluation_split=ARC2 holdout30 queries only
token_policy=greedy
reference_policy=top-token confidence divided by $REFERENCE_TEMPERATURE
reference_beta_control=0
reference_beta_treatment=$REFERENCE_BETA
trajectory_probability=unnormalized sum of sequential Plackett-Luce log probabilities
kl_estimator=stopped trajectory current-old importance x (1 + log current/reference) score gradient
scheduler_steps=$STEPS
milestones=${MILESTONES[*]}
prompt_batch=$PROMPT_BATCH
group_size=$GROUP_SIZE
learning_rate=$LR cosine with 100-step warmup
boundary_reward_coef=$BOUNDARY_REWARD_COEF
selection=AIRV32 NFE16 pass@2 then pass@1 pass@5 pass@10 cell; earliest step breaks ties
airv128_gate=best trained arm must strictly beat both deterministic and stochastic confidence
eval_seed=$EVAL_SEED
EOF

checkpoint_valid() {
  local path="$1" step="$2" beta="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_SHA" "$step" "$beta" <<'PY_CHECKPOINT'
import math, sys, torch
x = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert x["schema_version"] == 1
assert x["policy_semantics"] == "revocable_confidence_reference_ordered_prefix_v1"
assert x["source_checkpoint_sha256"] == sys.argv[2]
assert int(x["training_step"]) == int(sys.argv[3])
c = x["scheduler_config"]
assert c["prior_feature_index"] == 0
assert c["prior_transform"] == "identity"
assert math.isclose(float(c["prior_logit_scale"]), 20.0)
t = x["training_config"]
assert t["token_policy"] == "greedy"
assert t["reference_policy"] == "stochastic_top_token_confidence_plackett_luce"
assert math.isclose(float(t["confidence_reference_temperature"]), 0.05)
assert math.isclose(float(t["reference_kl_coef"]), float(sys.argv[4]))
expected = "reference_kl_only_update" if float(sys.argv[4]) > 0 else "skip_optimizer_update"
assert t["zero_advantage_behavior"] == expected
PY_CHECKPOINT
}

train_arm() {
  local name="$1" beta="$2"
  local out="$RUN_ROOT/$name"
  if checkpoint_valid "$out/revocable_scheduler_step_500.pt" 500 "$beta" 2>/dev/null; then
    return
  fi
  if test -e "$out/scheduler_run.json"; then
    echo "incomplete $name arm exists; refusing overwrite" >&2
    exit 1
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "drm_w2048_confidence_reference_${name}_500" \
      --steps "$STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 100 --min-lr-ratio 0.1 --policy-epochs 2 \
      --ppo-clip 0.5 --entropy-coef 0 --advantage-normalization center \
      --adam-beta2 0.99 --weight-decay 0.1 --max-grad-norm 0.2 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --confidence-reference-temperature "$REFERENCE_TEMPERATURE" \
      --reference-kl-coef "$beta" --save-initial-checkpoint \
      --checkpoint-interval 50 --checkpoint-keep 12 --seed "$SEED" \
      --disable-compile --wandb-mode online
}

train_arm beta0 0
train_arm beta1e4 "$REFERENCE_BETA"
for arm_beta in "beta0 0" "beta1e4 $REFERENCE_BETA"; do
  read -r arm beta <<<"$arm_beta"
  for step in 0 "${MILESTONES[@]}"; do
    checkpoint_valid "$RUN_ROOT/$arm/revocable_scheduler_step_$step.pt" "$step" "$beta"
  done
done

# Both causal arms must start from the exact same scheduler tensors.
"$PY" - "$RUN_ROOT/beta0/revocable_scheduler_step_0.pt" \
  "$RUN_ROOT/beta1e4/revocable_scheduler_step_0.pt" <<'PY_IDENTICAL'
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
assert a["scheduler_state_dict"].keys() == b["scheduler_state_dict"].keys()
for key in a["scheduler_state_dict"]:
    torch.testing.assert_close(a["scheduler_state_dict"][key], b["scheduler_state_dict"][key])
PY_IDENTICAL

metrics_valid() {
  local path="$1" views="$2" learned="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$views" "$learned" <<'PY_METRICS'
import json, math, sys
x = json.load(open(sys.argv[1])); views = int(sys.argv[2])
m = x["metrics"]; group = "ARC/arc2_holdout30"
for k in (1, 2, 5, 10, views):
    assert math.isfinite(float(m[f"{group}/pass@{k}"]))
assert bool(x["benchmark"]["revocable_scheduler"]["enabled"]) == bool(int(sys.argv[3]))
assert int(x["benchmark"]["diffusion_num_inference_steps"]) == 16
PY_METRICS
}

evaluate_one() {
  local tag="$1" views="$2" scheduler="${3:-}" confidence="${4:-false}"
  local out="$RUN_ROOT/evals/$tag/airv$views/step_5000"
  local metrics="$out/metrics.json"
  local learned=0 scheduler_args=()
  if test -n "$scheduler"; then
    learned=1
    scheduler_args=(--revocable-scheduler-checkpoint "$scheduler")
  fi
  if metrics_valid "$metrics" "$views" "$learned"; then return; fi
  mkdir -p "$(dirname "$out")"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$(dirname "$out")" \
      --step 5000 "${scheduler_args[@]}" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" "data_paths_test=[$SUITES/aug$views]" \
      eval_seed="$EVAL_SEED" arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$views" "$learned"
}

evaluate_one deterministic_confidence 32 "" true
evaluate_one stochastic_reference 32 \
  "$RUN_ROOT/beta0/revocable_scheduler_step_0.pt"
for arm in beta0 beta1e4; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "${arm}_step${step}" 32 \
      "$RUN_ROOT/$arm/revocable_scheduler_step_$step.pt"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); group = "ARC/arc2_holdout30"
def row(tag, arm=None, step=0, views=32):
    x = json.loads((root / f"evals/{tag}/airv{views}/step_5000/metrics.json").read_text())
    m = x["metrics"]
    return {"tag": tag, "arm": arm, "scheduler_step": step,
            **{f"pass@{k}": m[f"{group}/pass@{k}"] for k in (1,2,5,10,views)},
            "cell_accuracy": m["all"]["accuracy"]}
def key(x):
    return tuple(x[n] for n in ("pass@2","pass@1","pass@5","pass@10","cell_accuracy")) + (-x["scheduler_step"],)
baselines = [row("deterministic_confidence"), row("stochastic_reference")]
trained = [row(f"{arm}_step{step}", arm, step) for arm in ("beta0","beta1e4") for step in (100,250,500)]
winner = max(trained, key=key); best_baseline = max(baselines, key=key)
payload = {"selection_protocol": "pass@2,p1,p5,p10,cell; earliest step breaks ties",
           "baselines": baselines, "trained": trained, "winner": winner,
           "best_baseline": best_baseline, "promote": key(winner) > key(best_baseline)}
(root / "winner.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SELECT

PROMOTE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promote"]))' "$RUN_ROOT/winner.json")"
if test "$PROMOTE" -eq 1; then
  WINNER_TAG="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["tag"])' "$RUN_ROOT/winner.json")"
  WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["arm"])' "$RUN_ROOT/winner.json")"
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
  evaluate_one winner 128 "$RUN_ROOT/$WINNER_ARM/revocable_scheduler_step_$WINNER_STEP.pt"
  evaluate_one deterministic_confidence 128 "" true
  evaluate_one stochastic_reference 128 "$RUN_ROOT/beta0/revocable_scheduler_step_0.pt"
fi

"$PY" - "$RUN_ROOT" "$PROMOTE" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); promote = bool(int(sys.argv[2]))
summary = {
    "protocol": "conditional confidence-reference revocable scheduler UPO",
    "paper_faithful": False,
    "source_checkpoint_update": False,
    "query_labels_used_for_training": False,
    "conditional_gate": json.loads((root / "conditional_gate.json").read_text()),
    "airv32_selection": json.loads((root / "winner.json").read_text()),
    "airv128_confirmation_triggered": promote,
}
if promote:
    summary["airv128_metrics"] = {
        tag: json.loads((root / f"evals/{tag}/airv128/step_5000/metrics.json").read_text())
        for tag in ("winner", "deterministic_confidence", "stochastic_reference")
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE"
echo "[$(date -Is)] conditional confidence-reference scheduler experiment complete"
