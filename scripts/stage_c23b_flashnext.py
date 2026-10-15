#!/usr/bin/env python3
"""Build a small explicit C23b source/input bundle; never copy model/run/token files.

Deployment is a separate scp + atomic queue install. This command uses no GPU,
network, Docker, credentials, model weights or evaluation answers.
"""
import argparse
import json
from pathlib import Path
import shutil

from c23_flashnext_prune import patch_source
from c23_flashnext_routing import atomic_json, make_panel, patch_capture, sha

ROOT = Path(__file__).resolve().parents[1]
TRAINING_SHA = "779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5"
CONNECTOR_SHA = "2ce70bd091ca8324ab360aa3b7b63760ef277916bb7228ecfa38f93977473b93"
CONFIG_SHA = "398a70206b70c0150bbc6a29f9e4646f51ec9bf195295ca7fe743d342ec80eec"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-runner", type=Path, required=True)
    parser.add_argument("--connector", type=Path, required=True)
    parser.add_argument("--direct-manifest", type=Path, required=True)
    args = parser.parse_args()
    training = ROOT / "data/arc-agi-2_training_challenges.json"
    if sha(training) != TRAINING_SHA or sha(args.connector) != CONNECTOR_SHA:
        raise ValueError("frozen training challenges or q33 connector changed")
    out = args.output.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("stage generated source/input artifacts outside the Git repository")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name in ("c23_flashnext_prune.py", "c23_flashnext_routing.py", "c23_flashnext_capture_driver.py",
                 "c23_gh200_guard.py", "stage_c23b_flashnext.py"):
        shutil.copyfile(ROOT / "scripts" / name, out / name)
        files.append(name)
    for name in ("c23_flashnext_job.sh", "q33a_flashnext_routing_capture.sh",
                 "q33b0_flashnext_pruned25_dev40.sh",
                 "q33b_flashnext_pruned_dev40.sh", "q33c_flashnext_pruned375_dev40.sh"):
        shutil.copyfile(ROOT / "scripts/memhole/gh200_queue" / name, out / name)
        files.append(name)
    shutil.copyfile(args.connector, out / "connector_mrv2.py")
    raw = args.source_runner.read_bytes()
    (out / "source").mkdir(exist_ok=True)
    (out / "source/moe_runner.py").write_bytes(raw)
    (out / "moe_runner_capture.py").write_text(patch_capture(raw))
    (out / "moe_runner_pruned.py").write_text(patch_source(raw, "gh200-logits"))
    atomic_json(out / "allowed_checkpoint.json", dict(
        path="/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c",
        read_only=True, user_authorized_arc3_read_only=True,
        authorization="C23b brief 2026-10-15; checkpoint/connector read-only exception only"))
    challenges, targets = make_panel(json.loads(training.read_text()))
    atomic_json(out / "training60_challenges.json", challenges)
    for split, entries in targets.items():
        atomic_json(out / f"{split}_targets.json", entries)
    atomic_json(out / "panel.json", dict(
        format="arc-routing-panel-v1", training_only=True, training_sha256=TRAINING_SHA,
        selection="SHA256(C23b-20261015:task_id), 60 tasks, test input 0; first 12 held out",
        splits=targets, challenge_sha256=sha(out / "training60_challenges.json")))
    files += ["connector_mrv2.py", "source/moe_runner.py", "moe_runner_capture.py", "moe_runner_pruned.py",
              "allowed_checkpoint.json", "training60_challenges.json", "usage_targets.json", "heldout_targets.json", "panel.json"]
    direct = json.loads(args.direct_manifest.read_text())["direct_inputs"]
    if set(direct) != {"direct_arm.py", "arcprize_system_prompt.txt", "eval120_challenges.json", "dev40_targets_20261013.json"}:
        raise ValueError("unrecognized frozen q33 direct input receipt")
    atomic_json(out / "stage_manifest.json", dict(
        format="arc-c23b-stage-v1", status="source/input staged; no GPU smoke or measured deep-prune accuracy",
        files={name: sha(out / name) for name in sorted(files)},
        direct_inputs=direct, checkpoint_config_sha256=CONFIG_SHA,
        readonly_checkpoint=True, no_arc3_writes=True,
        calibration="ARC-2 training only; no evaluation answers; 48 ranking / 12 held out"))
    print(json.dumps(dict(files=len(files), stage_manifest_sha256=sha(out / "stage_manifest.json"),
                          panel_sha256=sha(out / "panel.json"), output=str(out)), indent=2))


if __name__ == "__main__":
    main()
