#!/usr/bin/env python3
"""Drive the frozen q33 direct harness on two disjoint ARC-2 training splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from c23_flashnext_routing import atomic_json, derive_masks, sha, validate_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    panel = json.loads((args.stage / "panel.json").read_text())
    if not panel["training_only"] or set(panel["splits"]) != {"usage", "heldout"}:
        raise ValueError("invalid training panel")
    tasks = [{t for t, _ in panel["splits"][split]} for split in ("usage", "heldout")]
    if tasks[0] & tasks[1] or [len(s) for s in tasks] != [48, 12]:
        raise ValueError("expected 48 ranking and 12 held-out training tasks")
    if sha(args.stage / "training60_challenges.json") != panel["challenge_sha256"]:
        raise ValueError("training challenges changed")
    for name in ("panel.json", "usage_targets.json", "heldout_targets.json", "training60_challenges.json"):
        (args.out / name).write_bytes((args.stage / name).read_bytes())
    stats_dir = args.out / "routing"
    common = [sys.executable, str(args.direct / "direct_arm.py"),
              "--challenges", str(args.stage / "training60_challenges.json"),
              "--base-url", f"http://127.0.0.1:{args.port}",
              "--model", "primitive-ai/Qwen3.8-Flash-Next-NVFP4", "--effort", "xhigh",
              "--max-tokens", "24576", "--chain-max-tokens", "24576", "--attempts", "1",
              "--seed-base", "20261013", "--concurrency", "6", "--chain-tests",
              "--context-tokens", "139264", "--template", str(args.direct / "arcprize_system_prompt.txt"),
              "--save-traces"]
    phases = {}
    try:
        # Held-out tasks run first so their mass is available even if the usage
        # phase reaches the overall cap. Their statistics NEVER rank experts.
        for split in ("heldout", "usage"):
            remaining = args.deadline - time.time()
            if remaining < 120:
                raise RuntimeError("insufficient wall time for another capture phase")
            seconds = int(min(1200, remaining * .35)) if split == "heldout" else int(remaining - 45)
            out = args.out / split
            out.mkdir()
            atomic_json(stats_dir / "control.json", dict(split=split))
            command = common + ["--targets", str(args.stage / f"{split}_targets.json"),
                                "--out", str(out), "--deadline-seconds", str(max(1, seconds - 60))]
            atomic_json(out / "command.json", dict(argv=command, timeout_seconds=seconds))
            timed_out = False
            with (out / "direct.log").open("w") as log:
                try:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=seconds, check=True)
                except subprocess.TimeoutExpired:
                    timed_out = True
            records_path = out / "records.jsonl"
            records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
            valid = [r for r in records if not r.get("error") and r.get("attempt") == 1
                     and (r.get("usage") or {}).get("prompt_tokens", 0) > 0
                     and (r.get("usage") or {}).get("completion_tokens", 0) > 0]
            completed = {r["task"] for r in valid}
            phases[split] = dict(scheduled_tasks=len(panel["splits"][split]), completed_tasks=len(completed),
                                 records=len(records), timed_out=timed_out,
                                 prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in valid),
                                 completion_tokens=sum(r["usage"]["completion_tokens"] for r in valid))
            atomic_json(args.out / "capture_progress.json", phases)
            if len(completed) < 6:
                raise RuntimeError(f"fewer than six completed tasks in {split}")
            if split == "heldout" and (timed_out or len(completed) != 12):
                # Never switch split while a held-out HTTP request might still
                # be executing on the server.
                raise RuntimeError("held-out phase incomplete; refusing to mix split populations")
    finally:
        atomic_json(stats_dir / "control.json", dict(split="off"))
    ended = time.time()
    while True:
        if (stats_dir / "ERROR.json").exists():
            raise RuntimeError((stats_dir / "ERROR.json").read_text())
        snapshots = list(stats_dir.glob("routing_*.json"))
        if len(snapshots) > 1:
            raise RuntimeError("expected exactly one TP1 routing worker")
        if snapshots:
            value = json.loads(snapshots[0].read_text())
            if value["updated_unix"] > ended:
                validate_snapshot(value)
                break
        if time.time() - ended > 30:
            raise RuntimeError("no complete fresh routing snapshot")
        time.sleep(1)
    atomic_json(args.out / "routing_final.json", value)
    provenance = dict(run=str(args.out), panel_sha256=sha(args.out / "panel.json"),
                      snapshot_sha256=sha(args.out / "routing_final.json"),
                      stage_manifest_sha256=sha(args.stage / "stage_manifest.json"),
                      phases=phases, scheduled_tasks=60,
                      population=value["population"],
                      usage_complete=phases["usage"]["completed_tasks"] == 48)
    masks = args.out / "masks"
    masks.mkdir()
    manifest = dict(format="arc-routing-masks-ready-v1", training_only=True,
                    provenance=provenance, masks={})
    for tag, mask in derive_masks(value, provenance).items():
        path = masks / f"prune{tag}.json"
        atomic_json(path, mask)
        manifest["masks"][tag] = dict(sha256=sha(path), fraction=mask["fraction"],
                                     heldout_routing_on_pruned=mask["heldout_routing_on_pruned"])
    # The single publication point is last: failures never publish READY.
    atomic_json(masks / "READY.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
