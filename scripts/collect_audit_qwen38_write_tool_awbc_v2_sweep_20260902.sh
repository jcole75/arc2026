#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_20260902.json
panel=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_gate16_panel_20260902.json
trainer=$repo/scripts/train_qwen38_opencode_verifier_awbc_checkpoint_arm.py
launcher=$repo/scripts/launch_gh200b_qwen38_write_tool_awbc_v2_sweep_20260902.sh
service=$repo/scripts/arc-gh200b-qwen38-write-tool-awbc-v2-sweep-20260902.service
expected_plan_sha=ab4f9344a63a7e34871789d56097457b5c6ae18e6400517d15dd850ee09c1f49
expected_panel_sha=85924132f7a03204a4c3b4f149e2ac71cb6713e8a34ee3d0085443bbaf1ea20b
expected_trainer_sha=29ba37672c4c4f85a6e39cb77ed90f034ed4a336d86946e2500c1af5c0769fed
expected_launcher_sha=ba0385226905bd48742c06e5731e170aa69a3b9ef364b83fba9a7017f7d4dc28
expected_service_sha=6e502dcfed0163e543490c378fefef675b06afd2e87dcae995a2f9392b749f5d

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
if [[ -s "$receipt" ]]; then exit 0; fi
[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]
[[ "$(sha256sum "$service" | awk '{print $1}')" == "$expected_service_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/SWEEP_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote write-tool AWBC v2 sweep failed; preserving remote artifacts for diagnosis'
    exit 1
  fi
  sleep 30
done

ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/SERVER_RESTORED'; cd '$remote'; sha256sum -c --quiet SHA256SUMS"
mkdir -p "$staging/remote" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
python3 - "$staging/remote" "$remote" <<'PY'
from pathlib import Path
import hashlib
import sys

root = Path(sys.argv[1])
remote = sys.argv[2].rstrip("/") + "/"
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, recorded = line.split(maxsplit=1)
    recorded = recorded.removeprefix("*")
    if not recorded.startswith(remote):
        raise SystemExit(f"remote manifest path escaped root: {recorded}")
    relative = recorded[len(remote):]
    path = root / relative
    if not path.is_file():
        raise SystemExit(f"missing mirrored file: {relative}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"mirrored file hash mismatch: {relative}")
PY
install -m 0444 "$plan" "$panel" "$trainer" "$launcher" "$service" "$staging/frozen/"

python3 - "$staging/remote" <<'PY'
from pathlib import Path
import json
import math
import sys

root = Path(sys.argv[1])
summary = json.loads((root / "SWEEP_SUMMARY.json").read_text())
assert summary["status"] == "complete"
assert summary["arms"] == 3
assert summary["checkpoints"] == 12
assert summary["decision"] == "REQUIRE_FRESH_NATIVE_WRITE_GENERATION_GATE"
assert summary["promotion"] is False
rows = summary["rows"]
expected = {
    (arm, checkpoint)
    for arm in ("write_awbc_lr1e6", "write_awbc_lr5e6", "write_awbc_lr2e5")
    for checkpoint in (4, 8, 16, 32)
}
assert {(row["arm_id"], int(row["checkpoint"])) for row in rows} == expected
for row in rows:
    assert row["diagnostic_only"] is True
    for key in (
        "base_validation_cross_entropy",
        "adapter_validation_cross_entropy",
        "adapter_weighted_validation_cross_entropy",
        "relative_validation_cross_entropy",
    ):
        assert math.isfinite(float(row[key]))
    arm = root / "arms" / row["arm_id"]
    checkpoint = arm / f"checkpoint-{int(row['checkpoint'])}"
    receipt = json.loads((arm / "training_receipt.json").read_text())
    assert receipt["corpus_objective"] == "native_write_tool_verifier_advantage_weighted_behavior_cloning"
    assert receipt["label_safety"]["query_solutions_used"] is False
    assert receipt["label_safety"]["test_inputs_in_model_messages"] is False
    assert (arm / "COMPLETE").is_file()
    assert (checkpoint / "metrics.json").is_file()
    assert (checkpoint / "adapter" / "adapter_model.safetensors").is_file()
PY

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' |
  sort -z | while IFS= read -r -d '' path; do
    sha256sum "$staging/$path" | sed "s#  $staging/#  #"
  done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
audit_utc=$(date -u +%FT%TZ)
printf 'utc=%s\nstatus=complete\nquality_evidence=diagnostic_only\npromotion=false\n' \
  "$audit_utc" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' \
  "$audit_utc" "$archive" "$manifest_sha" >"$receipt"
chmod a-w "$receipt"
ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/SWEEP_COMPLETE'; test -s '$remote/SERVER_RESTORED'; printf 'utc=%s\\narchive_manifest_sha256=%s\\n' '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
say 'write-tool AWBC v2 sweep audited and checksum-sealed; checkpoints remain unpromoted'
