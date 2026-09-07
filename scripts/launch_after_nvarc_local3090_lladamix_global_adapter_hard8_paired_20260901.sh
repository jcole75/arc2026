#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
predecessor=arc-local3090-nvarc93k-arc15-hard51-80-after-current-20260901.service
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_nvarc_v2_global_adapter_hard8_paired_local3090_20260901_retry2
plan=$repo/docs/experiments/architects_lladamix_nvarc_v2_global_adapter_hard8_paired_local3090_plan_20260901.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
model=/media/jcole75/8T/arc2026-models/kaggle/dfranzen-lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit-v1/model
source_archive=/media/jcole75/8T/arc2026-runs/architects_lladamix_s175k_4bit_nvarc_v2_qlora_curve50_easy4_local3090_20260901
adapter0=$source_archive/checkpoint-000000
adapter50=$source_archive/checkpoint-000050
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
python=$repo/.venv/bin/python
runner=$repo/scripts/run_architects_llada_ttt_curve.py
scorer=$repo/scripts/score_architects_llada_holdout.py

while systemctl --user is-active --quiet "$predecessor"; do
  sleep 30
done

[[ ! -e "$root" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == 566d5704ab3824544091b9a5c17c44a777d7de3d3a8ff9ab2de2d8503183ca10 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 4f88226bb5e9e0ee7a18769c46f78043c54ee855ea88ac77b0d91bbf94b802e3 ]]
[[ "$(sha256sum "$model/model.safetensors" | cut -d' ' -f1)" == 682c68f03ca5710877b27009a22bd239dc009eea81f47a6d76d118398d16053e ]]
[[ "$(sha256sum "$adapter0/adapter_model.safetensors" | cut -d' ' -f1)" == 513eac6fbf9e5de120f3fb138a3fbb5e3a6f25ad16dac08fa4c911f216dd5d27 ]]
[[ "$(sha256sum "$adapter0/adapter_config.json" | cut -d' ' -f1)" == ab6bb91235fd36555d7783db56079b3fbb219a2e13e774906229e378de92b09b ]]
[[ "$(sha256sum "$adapter50/adapter_model.safetensors" | cut -d' ' -f1)" == 3e97f460c0c19e4ee1afa58fc9c396fe1eb7190d276669bb1fae17bd9401678d ]]
[[ "$(sha256sum "$adapter50/adapter_config.json" | cut -d' ' -f1)" == ab6bb91235fd36555d7783db56079b3fbb219a2e13e774906229e378de92b09b ]]
[[ "$(sha256sum "$challenges" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
(cd "$source_archive" && sha256sum -c --quiet SHA256SUMS)

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
task_ids = plan["panel"]["task_ids"]
if len(task_ids) != 8 or sum(len(challenges[value]["test"]) for value in task_ids) != 13:
    raise SystemExit("hard8 panel drift")
if plan["ttt"]["steps"] != 1 or plan["ttt"]["evaluation_checkpoints"] != [0, 1]:
    raise SystemExit("paired adapter checkpoint contract drift")
if plan["inference"]["recursions"] != 4 or plan["inference"]["batch_size"] != 2:
    raise SystemExit("inference contract drift")
for name, expected in plan["runtime"]["package_versions"].items():
    if name == "python":
        actual = sys.version.split()[0]
    elif name == "torch":
        import torch
        actual = str(torch.__version__)
    else:
        actual = metadata.version(name)
    if actual != expected:
        raise SystemExit(f"runtime drift for {name}: {actual} != {expected}")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
sha256sum "$plan" >"$root/PLAN_SHA256"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

for arm in step0 step50; do
  adapter=$adapter0
  [[ "$arm" == step50 ]] && adapter=$adapter50
  timeout --signal=TERM --kill-after=60 1800 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$python" -u "$runner" \
      --plan "$plan" \
      --challenges "$challenges" \
      --model "$model" \
      --initial-adapter "$adapter" \
      --output-dir "$root/$arm" \
      >"$root/$arm.log" 2>&1
  [[ -f "$root/$arm/COMPLETE" ]]
done

for arm in step0 step50; do
  for checkpoint in 0 1; do
    "$python" "$scorer" \
      --submission "$root/$arm/submission_step_${checkpoint}.json" \
      --solutions "$solutions" \
      --plan "$plan" \
      --output "$root/score_${arm}_checkpoint${checkpoint}.json"
  done
done

"$python" - "$root" "$solutions" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
solutions = json.loads(Path(sys.argv[2]).read_text())
plan = json.loads((root / "plan.json").read_text())
task_ids = plan["panel"]["task_ids"]

def load(path):
    return json.loads(Path(path).read_text())

def compare(before, after):
    gained = []
    lost = []
    for task_id in task_ids:
        for index, target in enumerate(solutions[task_id]):
            left = before[task_id][index]
            right = after[task_id][index]
            left_hit = target in (left["attempt_1"], left["attempt_2"])
            right_hit = target in (right["attempt_1"], right["attempt_2"])
            key = f"{task_id}_{index}"
            if right_hit and not left_hit:
                gained.append(key)
            if left_hit and not right_hit:
                lost.append(key)
    return gained, lost

arms = {}
for checkpoint in (0, 1):
    baseline = load(root / "step0" / f"submission_step_{checkpoint}.json")
    trained = load(root / "step50" / f"submission_step_{checkpoint}.json")
    gained, lost = compare(baseline, trained)
    baseline_score = load(root / f"score_step0_checkpoint{checkpoint}.json")
    trained_score = load(root / f"score_step50_checkpoint{checkpoint}.json")
    arms[str(checkpoint)] = {
        "baseline": baseline_score,
        "trained": trained_score,
        "delta_official_top2_points": (
            trained_score["official_top2_points"] - baseline_score["official_top2_points"]
        ),
        "gained_query_keys": gained,
        "lost_query_keys": lost,
    }

primary = arms["0"]
decision = {
    "schema_version": "architects-lladamix-global-adapter-hard8-paired-decision-v1",
    "status": "complete",
    "panel_role": plan["panel"]["role"],
    "generation_used_test_labels": False,
    "training_used_test_labels": False,
    "offline_scorer_used_test_labels": True,
    "arms": arms,
    "promotion": {
        "approved": bool(
            primary["delta_official_top2_points"] > 0
            and not primary["lost_query_keys"]
        ),
        "primary_checkpoint": 0,
        "requires_positive_official_top2_delta": True,
        "requires_zero_lost_queries": True,
        "checkpoint1_is_exploratory": True,
    },
}
(root / "DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
print(json.dumps(decision["promotion"], sort_keys=True))
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
install -d "$root/provenance"
install -m 0444 "$0" "$runner" "$scorer" "$root/provenance/"
python3 - "$root" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "SHA256SUMS":
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
