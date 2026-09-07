#!/usr/bin/env bash
set -Eeuo pipefail

# Controller-only post-terminal collector. It must be started only after the
# user releases the GH200 and a fresh ownership audit writes the environment
# receipt consumed by the matching remote service.
: "${AWBC_GH200_HOST:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_CONTAINER:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_CONTAINER_ID:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_MODEL_ID:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_IMAGE_ID:?set from a fresh ownership audit}"
: "${AWBC_OWNERSHIP_RECEIPT_SHA256:?set from a fresh ownership audit}"

repo=/home/jcole75/arc2026
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_awbc_v3_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_awbc_v3_gh200b_20260902
staging=${archive}.collecting
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json
contexts=$repo/eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902
challenges=$repo/data/arc-agi-2_evaluation_challenges.json
scorer=$repo/scripts/score_qwen38_opencode_full_context_awbc_validation.py
selector=$repo/scripts/select_qwen38_opencode_full_context_awbc_v3_checkpoint.py
generator=$repo/scripts/run_qwen38_opencode_full_context_awbc_validation.py
trainer=$repo/scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py
launcher=$repo/scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh
service=$repo/scripts/arc-gh200b-qwen38-full-context-awbc-v3-20260902.service
collector=$repo/scripts/collect_audit_qwen38_full_context_awbc_v3_20260902.sh
python=$repo/.venv/bin/python

expected_plan_sha=7e691e5d77cec9f962adb1bf73f11ddacd77565b09b5feae983301c05099cac9
expected_contexts_sha=bcf4ba7cf440f5efbf0bd597cd63a9c0f2713dcb463446733f3a6e87a2760ca8
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_scorer_sha=6f424f6e7abca606ebc17d45dfb4a34f07486976782e351e2ef69d5ccd432499
expected_selector_sha=813865ba6e9c78e799777c366d5ccd31579345f7a52a5cbeed2a0fdba54873f3
expected_generator_sha=fd5c6f06af563181c6135f298ede05534681ab0b49dd2a5e841bf597fd78334d
expected_trainer_sha=f188463ce70d1f5c37a7beeb44c54ea3bffb6310e021074b4f4a1edf286f9bea
expected_launcher_sha=bfcd67c5dcd5169ae3e508f6cfccb88eb907ffb5a83da470ad7257dd0d6ddd14
expected_service_sha=bf287ff727b98c2699bb1ebe9534d2ace03494cf081820836c2a362bbb66140b

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
file_sha() { sha256sum "$1" | awk '{print $1}'; }

verify_production_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$AWBC_GH200_HOST" bash -s -- \
    "$remote" "$AWBC_PRODUCTION_CONTAINER" "$AWBC_PRODUCTION_CONTAINER_ID" \
    "$AWBC_PRODUCTION_MODEL_ID" "$AWBC_PRODUCTION_IMAGE_ID" <<'SH'
set -Eeuo pipefail
root=$1
container=$2
container_id=$3
model_id=$4
image_id=$5
[[ -s "$root/REMOTE_COMPLETE" && -s "$root/SERVER_RESTORED" && ! -e "$root/FAILED" ]]
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sudo docker inspect --format '{{.Id}}' "$container")" == "$container_id" ]]
[[ "$(sudo docker inspect --format '{{.Image}}' "$container")" == "$image_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container")" == true ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$model_id" ]]
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
SH
}

if [[ -s "$receipt" ]]; then
  [[ -d "$archive" && -s "$archive/AUDIT_COMPLETE" && -s "$archive/SHA256SUMS" ]]
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say 'existing AWBC v3 archive remains checksum-valid'
  exit 0
fi

[[ "$(id -un)" == jcole75 ]]
[[ -x "$python" && ! -e "$archive" && ! -e "$staging" ]]
[[ "$(file_sha "$plan")" == "$expected_plan_sha" ]]
[[ "$(file_sha "$contexts/SHA256SUMS")" == "$expected_contexts_sha" ]]
[[ "$(file_sha "$challenges")" == "$expected_challenges_sha" ]]
[[ "$(file_sha "$scorer")" == "$expected_scorer_sha" ]]
[[ "$(file_sha "$selector")" == "$expected_selector_sha" ]]
[[ "$(file_sha "$generator")" == "$expected_generator_sha" ]]
[[ "$(file_sha "$trainer")" == "$expected_trainer_sha" ]]
[[ "$(file_sha "$launcher")" == "$expected_launcher_sha" ]]
[[ "$(file_sha "$service")" == "$expected_service_sha" ]]
(cd "$contexts" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(find "$contexts" -type f -iname '*solutions*' -print -quit)" ]]

say 'waiting for the exact remote terminal and rollback receipts'
while true; do
  state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$AWBC_GH200_HOST" \
    "if test -s '$remote/REMOTE_COMPLETE'; then echo complete; elif test -s '$remote/FAILED'; then echo failed; else echo running; fi" \
    2>/dev/null || true)
  case "$state" in
    complete) break ;;
    failed)
      say 'remote AWBC v3 gate failed; preserving remote evidence for diagnosis' >&2
      exit 20
      ;;
  esac
  sleep 30
done
verify_production_remote

mkdir -p "$staging/remote" "$staging/controller-audit" "$staging/frozen"
rsync -a --numeric-ids --protect-args "$AWBC_GH200_HOST:$remote/" "$staging/remote/"
(cd "$staging/remote" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$staging/remote/REMOTE_COMPLETE" && -s "$staging/remote/SERVER_RESTORED" ]]
[[ "$(file_sha "$staging/remote/POST_RELEASE_OWNERSHIP.json")" == "$AWBC_OWNERSHIP_RECEIPT_SHA256" ]]
install -m 0444 "$plan" "$scorer" "$selector" "$generator" "$trainer" "$launcher" "$service" "$collector" \
  "$staging/frozen/"
cp -a "$contexts" "$staging/frozen/validation-contexts"
install -m 0444 "$challenges" "$staging/frozen/arc-agi-2_evaluation_challenges.json"
[[ -z "$(find "$staging" -type f -iname '*solutions*' -print -quit)" ]]

say 'independently replaying demonstration-only verification from frozen responses'
for name in base checkpoint-2 checkpoint-4 checkpoint-9; do
  "$python" -u "$scorer" \
    --generated "$staging/remote/generation/$name.json" \
    --plan-path "$plan" --contexts-root "$contexts" --challenges "$challenges" \
    --scratch-root "$staging/controller-audit/scratch-$name" \
    --output "$staging/controller-audit/$name.json" --bwrap-bin /usr/bin/bwrap \
    >"$staging/controller-audit/$name.stdout.json"
done

"$python" -u "$selector" \
  --plan-path "$plan" --base-audit "$staging/controller-audit/base.json" \
  --arm-output "fullctx_lr1e6=$staging/remote/arms/fullctx_lr1e6" \
  --checkpoint-audit "fullctx_lr1e6:2=$staging/controller-audit/checkpoint-2.json" \
  --checkpoint-audit "fullctx_lr1e6:4=$staging/controller-audit/checkpoint-4.json" \
  --checkpoint-audit "fullctx_lr1e6:9=$staging/controller-audit/checkpoint-9.json" \
  --output "$staging/controller-audit/selection.json" \
  >"$staging/controller-audit/selection.stdout.json"

"$python" - "$staging" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
names = ("base", "checkpoint-2", "checkpoint-4", "checkpoint-9")
comparisons = {}
for name in names:
    remote = json.loads((root / "remote" / "audits" / f"{name}.json").read_text())
    local = json.loads((root / "controller-audit" / f"{name}.json").read_text())
    remote_summary = dict(remote["summary"])
    local_summary = dict(local["summary"])
    remote_summary.pop("host_verification_wall_seconds")
    local_summary.pop("host_verification_wall_seconds")
    assert remote_summary == local_summary, name
    for key in (
        "schema_version",
        "status",
        "plan_sha256",
        "scorer_sha256",
        "served_model_identity_sha256",
        "served_model_identity",
        "inputs",
        "sampling",
        "label_safety",
        "tasks",
        "samples",
        "promotion",
    ):
        assert remote[key] == local[key], (name, key)
    comparisons[name] = {
        "functional_metrics_match": True,
        "remote_host_verification_wall_seconds": remote["summary"]["host_verification_wall_seconds"],
        "controller_host_verification_wall_seconds": local["summary"]["host_verification_wall_seconds"],
        "summary": local_summary,
    }

remote_selection = json.loads((root / "remote" / "selection.json").read_text())
local_selection = json.loads((root / "controller-audit" / "selection.json").read_text())


def selected_identity(value):
    selected = value.get("selected_checkpoint")
    if selected is None:
        return None
    return [selected["arm_id"], int(selected["update"])]


def checkpoint_contract(value):
    return {
        (row["arm_id"], int(checkpoint["update"])): {
            "eligible": checkpoint["eligible"],
            "ineligibility_reasons": checkpoint["ineligibility_reasons"],
            "adapter_config_sha256": checkpoint["adapter_config_sha256"],
            "adapter_model_sha256": checkpoint["adapter_model_sha256"],
            "summary": checkpoint["audit"]["summary"],
        }
        for row in value["arms"]
        for checkpoint in row["checkpoints"]
    }


assert remote_selection["decision"] == local_selection["decision"]
assert remote_selection["promotion"] is local_selection["promotion"] is False
assert selected_identity(remote_selection) == selected_identity(local_selection)
assert checkpoint_contract(remote_selection) == checkpoint_contract(local_selection)
assert local_selection["decision"] in {"ADVANCE_TO_MATCHED_PRODUCTION_OPENCODE", "NO_CHECKPOINT"}
report = {
    "schema_version": "qwen38-opencode-full-context-awbc-controller-audit-v1",
    "status": "PASS",
    "label_safety": {
        "solutions_file_accepted": False,
        "query_labels_used": False,
        "test_inputs_executed": False,
        "training_demonstrations_only": True,
    },
    "audits": comparisons,
    "selection": {
        "decision": local_selection["decision"],
        "promotion": False,
        "selected_checkpoint": selected_identity(local_selection),
        "remote_and_controller_match": True,
    },
}
(root / "controller-audit" / "comparison.json").write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY

decision=$($python -c 'import json,sys; print(json.load(open(sys.argv[1]))["decision"])' \
  "$staging/controller-audit/selection.json")
find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' |
  sort -z | while IFS= read -r -d '' path; do
    sha256sum "$staging/$path" | sed "s#  $staging/#  #"
  done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
audit_utc=$(date -u +%FT%TZ)
printf 'utc=%s\nstatus=complete\ndecision=%s\npromotion=false\nlabel_safe=true\n' \
  "$audit_utc" "$decision" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(file_sha "$archive/SHA256SUMS")
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' \
  "$audit_utc" "$archive" "$manifest_sha" >"$receipt"
chmod a-w "$receipt"

verify_production_remote
ssh -o BatchMode=yes "$AWBC_GH200_HOST" bash -s -- "$remote" "$audit_utc" "$manifest_sha" <<'SH'
set -Eeuo pipefail
root=$1
audit_utc=$2
manifest_sha=$3
printf 'utc=%s\narchive_manifest_sha256=%s\n' "$audit_utc" "$manifest_sha" \
  >"$root/.LOCAL_AUDIT_COMPLETE.pending"
mv "$root/.LOCAL_AUDIT_COMPLETE.pending" "$root/LOCAL_AUDIT_COMPLETE"
SH
say "AWBC v3 independently audited and checksum-sealed: $decision"
