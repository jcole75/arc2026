#!/usr/bin/env bash
set -Eeuo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_transformer_code_micro_sft_r3_r8_step15_8k_retry2_gh200a_20260831
artifact=$root/adapter-step15
expected_plan_sha=8041ea2c57055d1254447efd10b67c01294e52f11924ef9ced66adcf1aafde8c
stale_assertion_sha=b5d0fd870f99a7a9135b8a2a8df00abbbc7521a261f49ba7bfb1dc20d0733503
served_model=qwen38-nvfp4

[[ "$(id -un)" == ubuntu ]]
[[ "$(hostname -s)" == 192-222-50-245 || "$(hostname -s)" == lambda-gh200-192-222-50-245 || "$(hostname -I)" == *192.222.50.245* ]]
[[ -f "$root/FAILED" && -f "$root/SERVER_RESTORED" ]]
[[ ! -e "$root/TRAINING_COMPLETE" && ! -e "$root/RECOVERY_AUDIT.json" ]]
[[ "$(sha256sum "$root/PLAN.json" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(cat "$root/FAILED")" == *"rc=1"* ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$served_model" ]]

script_sha=$(sha256sum "$0" | awk '{print $1}')
python3 - "$root" "$artifact" "$expected_plan_sha" "$stale_assertion_sha" "$script_sha" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
artifact = Path(sys.argv[2])
expected_plan_sha = sys.argv[3]
stale_assertion_sha = sys.argv[4]
script_sha = sys.argv[5]

receipt = json.loads((artifact / "training_receipt.json").read_text())
loss = json.loads((artifact / "loss.json").read_text())
provenance = json.loads((artifact / "provenance.json").read_text())
config = json.loads((artifact / "adapter" / "adapter_config.json").read_text())
failed_text = (root / "FAILED").read_text()

assert receipt["status"] == loss["status"] == provenance["status"] == "complete"
assert receipt["plan_sha256"] == provenance["plan_sha256"] == expected_plan_sha
assert receipt["hyperparameters"]["max_updates"] == 15
assert receipt["hyperparameters"]["max_length"] == 8192
assert loss["summary"]["updates"] == 15
assert loss["summary"]["microbatches"] == 120
assert len(loss["trace"]) == 15
assert provenance["heldout_test_consumed"] is False
assert provenance["evaluation_labels_consumed"] is False
assert provenance["memory_probe"]["is_longest_selected_sequence"] is True
assert provenance["memory_probe"]["record_tokens"] == provenance["selected_token_lengths"]["max"] == 7926
assert config["r"] == 8 and config["lora_alpha"] == 16
assert "rc=1" in failed_text

def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

adapter_model = artifact / "adapter" / "adapter_model.safetensors"
adapter_config = artifact / "adapter" / "adapter_config.json"
audit = {
    "schema_version": "qwen38-transformer-code-training-recovery-audit-v1",
    "status": "PASS",
    "created_unix": time.time(),
    "original_failed_marker_preserved": True,
    "original_failed_sha256": sha(root / "FAILED"),
    "failure_class": "post_training_artifact_gate_stale_plan_sha",
    "failure_detail": {
        "launcher_asserted_plan_sha256": stale_assertion_sha,
        "actual_plan_sha256": expected_plan_sha,
        "trainer_completed_before_assertion": True,
        "production_server_restored": True,
    },
    "training": {
        "updates": loss["summary"]["updates"],
        "microbatches": loss["summary"]["microbatches"],
        "tokens_seen": loss["summary"]["tokens_seen"],
        "final_loss": loss["summary"]["final_loss"],
        "memory_probe_longest_selected_sequence": True,
        "heldout_test_consumed": False,
        "evaluation_labels_consumed": False,
    },
    "adapter": {
        "adapter_model_bytes": adapter_model.stat().st_size,
        "adapter_model_sha256": sha(adapter_model),
        "adapter_config_sha256": sha(adapter_config),
    },
    "recovery_script_sha256": script_sha,
}
tmp = root / f".RECOVERY_AUDIT.json.tmp.{os.getpid()}"
tmp.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
tmp.replace(root / "RECOVERY_AUDIT.json")
PY

find "$root" -type f \
  ! -name SHA256SUMS \
  ! -name TRAINING_COMPLETE \
  ! -name TRAINING_COMPLETE_RECOVERED \
  ! -name SERVER_RESTORED \
  ! -name FAILED \
  -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nrecovery_audit=RECOVERY_AUDIT.json\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$root/TRAINING_COMPLETE_RECOVERED"
cp "$root/TRAINING_COMPLETE_RECOVERED" "$root/TRAINING_COMPLETE"
printf 'recovery_audit=PASS\noriginal_failed_marker=preserved\n'
