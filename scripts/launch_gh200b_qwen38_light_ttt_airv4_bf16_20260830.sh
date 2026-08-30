#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=${QWEN38_TTT_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-light-ttt-airv4-20260830}
root=${QWEN38_TTT_ROOT:-$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_gh200b_20260830}
archive=${QWEN38_TTT_ARCHIVE:-$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_archive_gh200b_20260830}
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
model_marker=$model/SNAPSHOT_COMPLETE.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
panel=$bundle/docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json
plan=${QWEN38_TTT_PLAN:-$bundle/docs/experiments/qwen38_light_ttt_airv4_bf16_gh200b_plan_20260830.json}
runner=$bundle/scripts/run_qwen38_light_ttt_airv.py
scorer=$bundle/scripts/score_qwen38_light_ttt_airv.py
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
production_container=qwen38-nvfp4-opencode-taskgroup-c30
task_ids=4c416de3,581f7754,62593bfd,7666fa5d
status=${QWEN38_TTT_STATUS:-$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_gh200b_20260830.status}
assistant_prefill=${QWEN38_TTT_ASSISTANT_PREFILL:-}

expected_runner_sha=${QWEN38_TTT_EXPECTED_RUNNER_SHA:-33ea88b1f9859e55f2d6d691a47797703c8388101c7d207590ea8166fa05c22a}
expected_scorer_sha=1fadc8607b60b1661839d118d0f327a47b131d8dc62375055cee0d71b4c8234a
expected_module_sha=69077397d2d09004e33dc179483a76e4ff08e58f70d805bf0b4a34713eb7270c
expected_arc_tools_sha=59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
expected_challenges_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
expected_solutions_sha=ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58
expected_model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
production_was_running=0
production_stopped=0

restore_production() {
  [[ "$production_was_running" == 1 ]] || return 0
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" != true ]]; then
    say "restoring preserved production container $production_container"
    sudo -n docker start "$production_container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 \
      && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
        | python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)' 2>/dev/null; then
      production_stopped=0
      say 'production vLLM restored and verified'
      return 0
    fi
    sleep 2
  done
  return 1
}

on_exit() {
  local rc=$?
  if [[ "$production_stopped" == 1 ]]; then
    restore_production || true
  fi
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" && ! -e "$archive" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$scorer" | awk '{print $1}')" == "$expected_scorer_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/qwen38_light_ttt_airv.py" | awk '{print $1}')" == "$expected_module_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/arc_tools.py" | awk '{print $1}')" == "$expected_arc_tools_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ "$(sha256sum "$model_marker" | awk '{print $1}')" == "$expected_model_marker_sha" ]]
if [[ -n "$assistant_prefill" && "$assistant_prefill" != "[[" ]]; then
  say "unsupported assistant prefill: $assistant_prefill" >&2
  exit 16
fi

python3 - "$panel" "$plan" "$challenges" <<'PY'
import json
import sys
from pathlib import Path

panel, plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
expected = ["4c416de3", "581f7754", "62593bfd", "7666fa5d"]
if panel.get("task_ids") != expected or plan.get("panel", {}).get("task_ids") != expected:
    raise SystemExit("frozen panel mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel selection is not label-free")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 6:
    raise SystemExit("query-count mismatch")
for task_id in expected:
    for row in challenges[task_id]["test"]:
        if set(row) != {"input"}:
            raise SystemExit("test output key present in challenge projection")
PY

for pattern in \
  '/train_qwen35_arc_opsd_lora\.py' \
  '/run_nvarc_opencode_fallback\.py' \
  '/orchestrate_opencode_experiment_queue\.py' \
  '/run_qwen38_light_ttt_airv\.py'; do
  if pgrep -af "$pattern" | grep -v 'pgrep -af' | grep -q .; then
    say "refusing launch because known work is active: $pattern" >&2
    exit 17
  fi
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'
[[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]
production_was_running=1

mkdir -p "$root"
{
  printf 'protocol=qwen38-light-ttt-airv4-bf16-gh200b-v1\n'
  printf 'created_at=%s\nquery_labels_used_for_training=false\n' "$(date -Is)"
  printf 'task_ids=%s\ntask_count=4\nquery_count=6\n' "$task_ids"
  printf 'assistant_prefill=%s\n' "$assistant_prefill"
  printf 'production_container=%s\n' "$production_container"
  sha256sum "$panel" "$plan" "$runner" "$scorer" "$challenges" "$solutions" "$model_marker"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$(date -Is)" >"$root/HANDOFF_READY"
say "stopping only preserved production vLLM for the bounded TTT/AIRV gate"
sudo -n docker stop --time 60 "$production_container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  [[ -n "$busy" ]] || break
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]] || { say "unexpected GPU process after production stop: $busy" >&2; exit 18; }

printf '%s\n' "$(date -Is)" >"$root/STARTED"
set +e
timeout --signal=TERM --kill-after=60 7200 \
  env PYTHONPATH="$bundle" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$runner" \
    --model-path "$model" \
    --challenges "$challenges" \
    --task-ids "$task_ids" \
    --output-dir "$root/generation" \
    --seed 20260830 \
    --max-length 8192 \
    --max-new-tokens 2048 \
    --max-inference-batch-size 8 \
    --inference-memory-fraction 0.94 \
    --train-batch-size 1 \
    --learning-rate 1e-5 \
    --lora-r 8 \
    --lora-alpha 16 \
    --assistant-prefill "$assistant_prefill" \
    2>&1 | tee "$root/run.log"
runner_status=${PIPESTATUS[0]}
set -e
[[ "$runner_status" == 0 ]]

python3 "$scorer" \
  --run "$root/generation/run.json" \
  --protocol "$root/generation/protocol.json" \
  --solutions "$solutions" \
  --output "$root/independent_score.json" >"$root/scorer.stdout.log"

python3 - "$root/generation/run.json" "$root/generation/protocol.json" "$root/independent_score.json" <<'PY'
import json
import sys
from pathlib import Path

run, protocol, score = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
if run.get("status") != "complete" or run.get("query_labels_used_for_training") is not False:
    raise SystemExit("generator incomplete or label-safety marker missing")
if protocol.get("solution_file_argument_supported") is not False:
    raise SystemExit("generator solution-file contract failed")
if protocol.get("contract", {}).get("test_output_keys_present") is not False:
    raise SystemExit("test-output key present")
if set(run.get("arms") or {}) != {"base_airv4", "ttt1_airv4"}:
    raise SystemExit("arm set mismatch")
if any((run["arms"][name].get("completed_rows") != 24) for name in run["arms"]):
    raise SystemExit("AIRV4 row count mismatch")
if score.get("status") != "passed" or score.get("query_labels_used_for_training") is not False:
    raise SystemExit("offline scorer failed")
PY

restore_production
mkdir -p "$archive"
cp --reflink=auto "$panel" "$plan" "$runner" "$scorer" "$archive/"
cp -a "$root" "$archive/run"
python3 - "$root/independent_score.json" "$archive/dashboard.html" <<'PY'
import html
import json
import sys
from pathlib import Path

score = json.loads(Path(sys.argv[1]).read_text())
rows = []
for name in ("base_airv4", "ttt1_airv4"):
    row = score[name]
    rows.append(
        "<tr><td>{}</td><td>{:.3f}</td><td>{:.3f}</td><td>{:.0f}</td><td>{:.0f}</td><td>{:.1f}</td></tr>".format(
            html.escape(name), row["official_top1"], row["official_top2"], row["strict_top1"],
            row["strict_top2"], row["selection_seconds"]
        )
    )
document = """<!doctype html><meta charset=utf-8><title>Qwen3.8 light TTT AIRV4</title>
<h1>Qwen3.8 light TTT/AIRV4 first gate</h1>
<table border=1><thead><tr><th>arm</th><th>official top1</th><th>official top2</th><th>strict top1</th><th>strict top2</th><th>selection seconds</th></tr></thead><tbody>{}</tbody></table>
<pre>{}</pre>""".format("".join(rows), html.escape(json.dumps(score, indent=2, sort_keys=True)))
Path(sys.argv[2]).write_text(document, encoding="utf-8")
PY
find "$archive" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
touch "$archive/AUDIT_COMPLETE"
printf 'runner_status=0\nfinal_status=complete\nfinished_at=%s\n' "$(date -Is)" >"$status"
printf '%s\n' "$(date -Is)" >"$root/COMPLETE"
say "light TTT/AIRV4 gate complete, audited, archived, and production restored"
