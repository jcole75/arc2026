#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_id=${LLADA_ARC2_RUN_ID:-architects_llada_step8_ttt16_arc2_sjf_disjoint8_local3090_20260901}
root=$repo/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
stage=${archive}.staging
plan=${LLADA_ARC2_PLAN:-$repo/docs/experiments/architects_llada_step8_ttt16_arc2_sjf_disjoint8_local3090_plan_20260901.json}
prepared=${LLADA_ARC2_PREPARED:-$repo/eval_out/architects_llada_step8_ttt16_arc2_sjf_disjoint8_prepared_20260901}
expected_plan_sha=${LLADA_ARC2_PLAN_SHA:-6c495daf51980d8d665e9f6f13372dcb968f8587e9df55ab23090756c663c14a}
expected_panel_sha=${LLADA_ARC2_PANEL_SHA:-3f02f644776c53129ddd8c23dbacba97a1779c7d055075740c9dfa88f8e08bae}
challenges=$prepared/challenges.json
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/work/staging/architects_llada_nvarc_v2_seed20260901_step8_adapter
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_ttt_curve.py
python=$repo/.venv/bin/python

failure_marker() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap failure_marker EXIT

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$root" && ! -e "$archive" && ! -e "$stage" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]
[[ "$(sha256sum "$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/receipt.json" | awk '{print $1}')" == f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052 ]]
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo 'refusing launch: local CUDA compute process already active' >&2
  exit 17
fi

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = ["20270e3b", "e8686506", "28a6681f", "dbff022c", "7b5033c1", "eee78d87", "b0039139", "4c3d4a41"]
if plan["panel"]["task_ids"] != expected or sorted(challenges) != sorted(expected):
    raise SystemExit("frozen task panel drift")
if plan["ttt"]["steps"] != 16 or plan["ttt"]["evaluation_checkpoints"] != [0, 16]:
    raise SystemExit("TTT16 checkpoint contract drift")
if plan["ttt"].get("early_stop_on_zero_shot_agreement") is not True:
    raise SystemExit("zero-agreement early-stop contract drift")
if any(set(row) != {"input"} for task in challenges.values() for row in task["test"]):
    raise SystemExit("test label present in generator challenges")
if metadata.version("transformers") != "4.57.0" or metadata.version("peft") != "0.20.0":
    raise SystemExit("isolated runtime version drift")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
cp --reflink=auto "$prepared/PREPARATION_RECEIPT.json" "$root/PREPARATION_RECEIPT.json"
date -Is >"$root/STARTED"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
(
  cd "$root"
  timeout --signal=TERM --kill-after=60 7200 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" \
      --initial-adapter "$adapter" --output-dir "$root/run"
) >"$root/run.log" 2>&1

[[ -f "$root/run/COMPLETE" && -s "$root/run/run.json" ]]
touch "$root/GENERATION_COMPLETE"
python3 scripts/score_architects_llada_holdout.py \
  --submission "$root/run/submission_step_0.json" --solutions "$solutions" \
  --plan "$plan" --output "$root/independent_score_step_0.json"
python3 scripts/score_architects_llada_holdout.py \
  --submission "$root/run/submission_step_16.json" --solutions "$solutions" \
  --plan "$plan" --output "$root/independent_score_step_16.json"
nvidia-smi -q -x >"$root/GPU_AFTER.xml"

python3 - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = json.loads((root / "run/run.json").read_text())
score0 = json.loads((root / "independent_score_step_0.json").read_text())
score16 = json.loads((root / "independent_score_step_16.json").read_text())
failures = []
if run.get("status") != "complete":
    failures.append("run status incomplete")
if run.get("query_labels_used_for_training") is not False:
    failures.append("query-label safety receipt failed")
if run.get("task_ids") != json.loads((root / "plan.json").read_text())["panel"]["task_ids"]:
    failures.append("task coverage drift")
if int(run.get("cuda_peak_reserved_bytes", 1 << 60)) > 24159191040:
    failures.append("L4 memory ceiling exceeded")
delta = float(score16["official_top2_points"]) - float(score0["official_top2_points"])
audit = {
    "format_version": 1,
    "protocol": "architects-llada-step8-ttt16-zero-agreement-arc2-sjf-disjoint8-independent-audit-v1",
    "status": "passed" if not failures else "failed",
    "query_labels_available_to_generation": False,
    "task_count": len(run["task_ids"]),
    "query_count": run["query_count"],
    "step0": score0,
    "step16": score16,
    "step16_minus_step0_official_top2": delta,
    "early_stopped_task_ids": run.get("early_stopped_task_ids") or [],
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "actual_l4_runtime_gate": {
        "approved": True,
        "seconds_per_task_one_l4": 312.3477076292038,
        "four_l4_projected_seconds_for_48_tasks": 3748.1724915504456,
    },
    "promotion_pass": not failures and delta > 0,
    "protocol_failures": failures,
}
(root / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
if failures:
    raise SystemExit("; ".join(failures))
PY

touch "$root/COMPLETE"
mkdir -p "$stage/run" "$stage/provenance" "$stage/input"
rsync -a --checksum "$root/" "$stage/run/"
install -m 0444 \
  "$repo/scripts/prepare_architects_llada_step8_arc2_sjf_disjoint8_20260901.py" \
  "$repo/scripts/run_archive_local3090_architects_llada_step8_arc2_sjf_disjoint8_20260901.sh" \
  "$repo/scripts/run_architects_llada_ttt_curve.py" \
  "$repo/scripts/score_architects_llada_holdout.py" \
  "$plan" "$stage/provenance/"
install -m 0444 "$challenges" "$prepared/PREPARATION_RECEIPT.json" "$stage/input/"
sha256sum "$solutions" >"$stage/input/SCORING_SOLUTIONS_SOURCE_SHA256"
touch "$stage/AUDIT_COMPLETE"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
mv "$stage" "$archive"
chmod -R a-w "$archive"
trap - EXIT
printf '[%s] immutable archive complete: %s\n' "$(date -Is)" "$archive"
