#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-dpo-base-pair-score-20260901
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_public_dpo_base_pair_score_gh200b_20260901
scorer=$bundle/scripts/score_qwen38_verified_dpo_pairs.py
trainer=$bundle/scripts/train_qwen38_verified_dpo_lora.py
helper=$bundle/scripts/train_qwen38_verified_teacher_mix_lora.py
plan=$bundle/docs/experiments/qwen38_verified_public_dpo_base_pair_score_plan_20260901.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
mutation=/lambda/nfs/east-3/arc2026-drm/data/qwen38_verified_public_dpo_mutation_v1_20260901
brevity=/lambda/nfs/east-3/arc2026-drm/data/qwen38_verified_public_dpo_v4_20260901
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_transformer_code_micro_sft_r3_r8_step15_8k_retry2_gh200a_20260831/runtime-overlay
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4
expected_scorer_sha=7c6bb985e84207bb6e10902ec7e8e391cb5acf03ee40337fd3b194e4224b3828
expected_trainer_sha=e5ff2b0608861579e12dd323f1153de8054b9bdf57fc8b6f41e0a852b08973df
expected_helper_sha=ebcf3a717ec97633f399f309cdab46eb74ad2d0a90e8888197555f9ec7f30a5b
expected_plan_sha=ebd564aace163940755e431c9202e5b90275ae2a24793bdb83e09c405b9b6308
expected_mutation_manifest_sha=4a5ddf7567e0fa5ccc33fefa0be9dbfd34f1ca80dc563a2abefdf941a09dede8
expected_brevity_manifest_sha=1a1664041997fed57deec0f5094d7ca8fe44e687bb09b232caff8985d334f1b2
service_name=arc-gh200b-qwen38-dpo-base-pair-score-20260901.service

server_stopped=false
say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

server_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$expected_model" ]]
}

restore_server() {
  set +e
  if [[ "$server_stopped" == true ]]; then
    say "restoring exact preserved vLLM container"
    sudo docker start "$container_name" >/dev/null
    for _ in $(seq 1 300); do
      if server_ready; then
        printf 'utc=%s\ncontainer=%s\nmodel=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_name" "$expected_model" >"$root/SERVER_RESTORED"
        server_stopped=false
        set -e
        return 0
      fi
      sleep 2
    done
    say "ERROR: production server did not become healthy after restore"
    set -e
    return 1
  fi
  set -e
}

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  if ! restore_server; then rc=97; fi
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" >"$root/FAILED"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -x "$python" && -d "$overlay" && -f "$model/SNAPSHOT_COMPLETE.json" ]]
[[ "$(sha256sum "$scorer" | awk '{print $1}')" == "$expected_scorer_sha" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$helper" | awk '{print $1}')" == "$expected_helper_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$mutation/SHA256SUMS" | awk '{print $1}')" == "$expected_mutation_manifest_sha" ]]
[[ "$(sha256sum "$brevity/SHA256SUMS" | awk '{print $1}')" == "$expected_brevity_manifest_sha" ]]
(cd "$mutation" && sha256sum -c --quiet SHA256SUMS)
(cd "$brevity" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null

mkdir -p "$root"
cp "$scorer" "$trainer" "$helper" "$plan" "$0" "$root/"
printf 'utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$root/STARTED"

actual_container_id=$(sudo docker inspect --format '{{.Id}}' "$container_name")
[[ "$actual_container_id" == "$expected_container_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container_name")" == true ]]
sudo docker inspect "$container_name" >"$root/preserved_container.inspect.json"
server_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')
[[ "$running" == 0 && "$waiting" == 0 ]]

mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3 == "active" || $3 == "activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 ]]
[[ "${active_arc[0]}" == "$service_name" ]]

say "running exact CPU/tokenizer/corpus preflight"
PYTHONPATH="$bundle/scripts:$overlay" "$python" -u "$scorer" \
  --model-path "$model" \
  --mutation-corpus "$mutation" \
  --brevity-corpus "$brevity" \
  --plan-path "$plan" \
  --output-dir "$root/base-pair-scores" \
  --progress-path "$root/scoring_progress.json" \
  --preflight-only \
  2>&1 | tee "$root/preflight.log"
grep -F '"status": "PASS"' "$root/preflight.log" >/dev/null
grep -F '"pairs": 72' "$root/preflight.log" >/dev/null
grep -F '"mutation_pairs": 65' "$root/preflight.log" >/dev/null
grep -F '"brevity_pairs": 7' "$root/preflight.log" >/dev/null

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
say "stopping only exact preserved zero-request container"
sudo docker stop --timeout 180 "$container_name" >/dev/null
server_stopped=true
for _ in $(seq 1 180); do
  if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then break; fi
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_name" "$actual_container_id" >"$root/HANDOFF_READY"

say "scoring all 72 public preference pairs under frozen BF16 base"
set +e
PYTHONPATH="$bundle/scripts:$overlay" CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=300s 3600s \
  "$python" -u "$scorer" \
  --model-path "$model" \
  --mutation-corpus "$mutation" \
  --brevity-corpus "$brevity" \
  --plan-path "$plan" \
  --output-dir "$root/base-pair-scores" \
  --progress-path "$root/scoring_progress.json" \
  2>&1 | tee "$root/score.log"
score_rc=${PIPESTATUS[0]}
set -e
[[ $score_rc -eq 0 ]]

"$python" - "$root" "$expected_plan_sha" "$expected_scorer_sha" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
plan_sha = sys.argv[2]
scorer_sha = sys.argv[3]
artifact = root / "base-pair-scores"
receipt = json.loads((artifact / "receipt.json").read_text())
summary = json.loads((artifact / "summary.json").read_text())
scores = json.loads((artifact / "pair_scores.json").read_text())
assert receipt["status"] == summary["status"] == scores["status"] == "complete"
assert receipt["plan_sha256"] == plan_sha
assert receipt["scorer_sha256"] == scorer_sha
assert receipt["label_safety"]["evaluation_labels_used"] is False
assert receipt["label_safety"]["holdout_query_labels_used"] is False
assert len(scores["pairs"]) == 72
assert summary["by_source"]["mutation"]["pairs"] == 65
assert summary["by_source"]["brevity"]["pairs"] == 7
hard = sorted(set(summary["hard_mutation_task_ids_summed_le_2"]) | set(summary["hard_mutation_task_ids_mean_token_nonpositive"]))
sufficient = len(hard) >= 16
decision = {
    "status": "complete",
    "decision": "PREREGISTER_HARD_DPO_CURVE" if sufficient else "MINE_NATURAL_PUBLIC_ROLLOUT_NEGATIVES",
    "synthetic_hard_pool_sufficient": sufficient,
    "hard_mutation_task_ids": hard,
    "hard_mutation_tasks": len(hard),
    "misranked_summed_tasks": len(summary["hard_mutation_task_ids_summed_nonpositive"]),
    "mutation_summary": summary["by_source"]["mutation"],
    "brevity_summary": summary["by_source"]["brevity"],
    "brevity_kept_separate": True,
    "next_step": (
        "task-disjoint 4/8/16/32 update correctness curve plus separate brevity lane"
        if sufficient
        else "generate natural same-task correct and incorrect public-training OpenCode rollouts"
    ),
}
(root / "DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
print(json.dumps(decision, sort_keys=True))
PY

restore_server
find "$root" -type f ! -name SHA256SUMS ! -name SCORE_COMPLETE -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nplan_sha256=%s\nscorer_sha256=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$expected_plan_sha" "$expected_scorer_sha" >"$root/SCORE_COMPLETE"
say "base pair scoring complete, audited, and production server restored"
