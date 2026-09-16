#!/usr/bin/env python3
"""Build v5: corrected attempt-2 writer with safe warm-server reuse."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from prepare_opencode_second_guess_diff_30min_v4_20260915 import (
    ROOT, RUNS, REMOTE, V1_ID, manifest, sha, patch_evaluator, patch_runner,
)
from run_opencode_fixed_run_budget import validate_bundle


TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v5"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v4"
SOURCE = RUNS / f"{V1_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_second_guess_diff_30min_v5_preparation_20260915.json"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label}: expected one anchor, got {text.count(old)}")
    return text.replace(old, new, 1)


def patch_controller(path: Path) -> None:
    text = path.read_text()
    text = replace_once(
        text,
        '                        "--second-guess-diff-max-chars", str(plan.get("second_guess_diff_max_chars", 6000))])\n',
        '                        "--second-guess-diff-max-chars", str(plan.get("second_guess_diff_max_chars", 6000)),\n'
        '                        "--second-guess-primary-publish-timeout", str(plan.get("second_guess_primary_publish_timeout", 15.0))])\n',
        "publish timeout forwarding",
    )
    text = replace_once(
        text,
        "    subprocess.run(create, check=True, stdout=(root / 'container_id.txt').open('w'))\n",
        "    reused_container = False\n"
        "    try:\n"
        "        existing = json.loads(subprocess.check_output(\n"
        "            ['sudo', 'docker', 'inspect', plan['container']], text=True))[0]\n"
        "    except subprocess.CalledProcessError:\n"
        "        existing = None\n"
        "    if existing is not None:\n"
        "        expected_mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])\n"
        "        actual_mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in existing['Mounts'])\n"
        "        if existing['State'].get('Running') or existing['State'].get('Status') != 'exited':\n"
        "            raise RuntimeError('Reusable model container is not safely stopped')\n"
        "        if (existing['Image'] != source['Image'] or existing['Config']['Entrypoint'] != ['vllm', 'serve']\n"
        "                or list(existing['Config']['Cmd']) != command or actual_mounts != expected_mounts\n"
        "                or existing['HostConfig'].get('NetworkMode') != 'host'\n"
        "                or existing['HostConfig'].get('IpcMode') != 'host'):\n"
        "            raise RuntimeError('Reusable model container identity differs from frozen server')\n"
        "        reused_container = True\n"
        "        write_json(root / 'container_reuse.json', {\n"
        "            'status': 'identity_verified_stopped_container_reused',\n"
        "            'container': plan['container'], 'observed_unix': time.time()})\n"
        "    else:\n"
        "        subprocess.run(create, check=True, stdout=(root / 'container_id.txt').open('w'))\n",
        "safe stopped-container reuse",
    )
    text = replace_once(
        text,
        "                subprocess.run(['sudo', 'docker', 'stop', '--time', '30', plan['container']],\n"
        "                    stdout=(folder / 'server_stop.txt').open('w'), check=True)\n",
        "                if plan.get('keep_server_running_after_run', False):\n"
        "                    write_json(folder / 'server_retained.json', {\n"
        "                        'status': 'running_for_compatible_successor',\n"
        "                        'container': plan['container'], 'retained_unix': time.time()})\n"
        "                else:\n"
        "                    subprocess.run(['sudo', 'docker', 'stop', '--time', '30', plan['container']],\n"
        "                        stdout=(folder / 'server_stop.txt').open('w'), check=True)\n",
        "retain warmed server",
    )
    path.write_text(text)


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    patch_evaluator(TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    patch_runner(TARGET / "scripts/run_nvarc_opencode_fallback.py")
    patch_controller(TARGET / "scripts/run_rlm_vision_pair.py")
    shutil.copy2(ROOT / "scripts/opencode_second_guess_diff.py", TARGET / "scripts/opencode_second_guess_diff.py")
    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update({
        "run_id": TARGET_ID,
        "experiment": TARGET_ID,
        "remote_output": str(REMOTE / TARGET_ID),
        "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
        "container": "arc-second-guess-diff-30min-s20-v4",
        "predecessor": str(REMOTE / PREDECESSOR_ID),
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "source_run_id": V1_ID,
        "source_bundle": str(SOURCE),
        "second_guess_primary_publish_timeout": 15.0,
        "keep_server_running_after_run": True,
        "dispatch_status": "prepared_not_uploaded_not_queued",
        "purpose": "Corrected attempt-2 pilot with compatibility-safe queue publication and warm-server retention.",
        "protocol_revision": "gpt6-pro-source-audit-v5-compatible-warm-server",
        "policy_frozen": True,
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(TARGET)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=TARGET, check=True)
    validate_bundle(TARGET)
    subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "py_compile",
        str(TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
        str(TARGET / "scripts/run_nvarc_opencode_fallback.py"),
        str(TARGET / "scripts/run_rlm_vision_pair.py"),
        str(TARGET / "scripts/opencode_second_guess_diff.py")], check=True)
    receipt = {
        "schema": "opencode-second-guess-diff-30min-preparation-v5",
        "status": "prepared_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(), "run_id": TARGET_ID,
        "predecessor_run_id": PREDECESSOR_ID,
        "bundle": str(TARGET), "manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "task_count": plan["task_count"], "query_count": plan["query_count"],
        "concurrency": plan["concurrency"], "budget_seconds": plan["external_budget_seconds"],
        "query_labels_deployed": False, "query_outputs_on_remote": False,
        "compatibility_fix": "omit passive publication kwargs when passive capture is disabled",
        "server_policy": "reuse identity-verified stopped v4 container and retain it running after terminal",
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(RECEIPT)


if __name__ == "__main__":
    main()
