#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft29_checkpoint_sweep_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft29_checkpoint_sweep_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_natural_direct_sft_checkpoint_plan_20260902.json
selection_plan=$repo/docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_20260902.json
trainer=$repo/scripts/train_qwen38_natural_direct_sft_checkpoint_arm.py
launcher=$repo/scripts/launch_gh200b_qwen38_canonical_sft29_sweep_20260902.sh
expected_plan_sha=ed452c076ef7460a3be8c81e394662eefa1140100d1d01f26ca3521a015a294d
expected_selection_plan_sha=6a885aaed946398efee39f801127e2d65a32762ab663d8c1fbd3bec951657f78
expected_trainer_sha=2d4be9b2675635a685f920c048502cd131338c7959f030cd4d5e230d2807e5c3
expected_launcher_sha=4a88c89d98ffc47d619403bbfb9619436c2191e84ffd8fa8791b2c0eb094676e

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
if [[ -s "$receipt" ]]; then exit 0; fi
[[ ! -e "$archive" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$selection_plan" | awk '{print $1}')" == "$expected_selection_plan_sha" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/SWEEP_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote canonical SFT sweep failed; preserving artifacts for diagnosis'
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
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"mirrored file hash mismatch: {relative}")
PY
install -m 0444 "$plan" "$selection_plan" "$trainer" "$launcher" \
  "$repo/docs/experiments/qwen38_canonical_sft29_gh200b_queue_receipt_20260902.json" \
  "$staging/frozen/"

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
assert summary["decision"] == "REQUIRE_FRESH_GENERATION_GATE"
assert summary["promotion"] is False
rows = summary["rows"]
assert len(rows) == 12
assert {(row["arm_id"], int(row["checkpoint"])) for row in rows} == {
    (arm, checkpoint)
    for arm in ("sft_lr1e6", "sft_lr5e6", "sft_lr1e5")
    for checkpoint in (4, 8, 16, 32)
}
for row in rows:
    assert row["diagnostic_only"] is True
    assert math.isfinite(float(row["base_validation_cross_entropy"]))
    assert math.isfinite(float(row["adapter_validation_cross_entropy"]))
    arm = root / "arms" / row["arm_id"]
    checkpoint = arm / f"checkpoint-{int(row['checkpoint'])}"
    assert (arm / "COMPLETE").is_file()
    assert (checkpoint / "metrics.json").is_file()
    assert (checkpoint / "adapter" / "adapter_model.safetensors").is_file()
PY

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' | sort -z | while IFS= read -r -d '' path; do
  sha256sum "$staging/$path" | sed "s#  $staging/#  #"
done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
audit_utc=$(date -u +%FT%TZ)
printf 'utc=%s\nstatus=complete\nquality_evidence=diagnostic_only\n' "$audit_utc" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' "$audit_utc" "$archive" "$manifest_sha" >"$receipt"
chmod a-w "$receipt"
ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/SWEEP_COMPLETE'; test -s '$remote/SERVER_RESTORED'; printf 'utc=%s\\narchive_manifest_sha256=%s\\n' '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
say 'canonical SFT sweep audited and checksum-sealed; checkpoints remain unpromoted'
