#!/usr/bin/env python3
"""Observe and host-score the matched text/image RLM training pair.

The remote runner executes the two arms sequentially after the uncapped public
run.  This process only synchronizes their receipts and computes training
equivalents locally; it never sends labels, scores, or feedback to the model.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import subprocess
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from opencode_prediction_checkpoints import (
    checkpoint_curve,
    coherent_candidate,
    publish_checkpoint,
    score_candidate,
)
import observe_opencode_rlm_training15 as training_observer


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "eval_out/opencode_rlm_vision_pair_training15_20260908"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_vision_pair_training15_20260908")
REMOTE = (
    "ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_vision_pair_training15_20260908/"
)
SSH_OPTIONS = (
    "ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes "
    "-o ConnectTimeout=10"
)
# The matched pair is queued behind the full120 run and has no local runtime
# bound.  A finite observer window can leave a healthy queued arm looking
# stale.  Tests may still set this to a number to exercise the explicit
# timeout/error path below.
OBSERVATION_SECONDS: float | None = None
ARMS = ("text", "images")
_LAST_FILE_MARKS: dict[str, tuple[int, int, int, int, int, int]] = {}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return {}


def _arm_archive(arm: str) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown vision-pair arm: {arm}")
    return ARCHIVE / arm


def _started_unix(archive: Path) -> float | None:
    for path in (archive / "GLOBAL_STARTED_UNIX", archive / "STARTED"):
        try:
            return float(path.read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError, ValueError):
            continue
    return None


def _score_arm(arm: str) -> dict[str, Any] | None:
    """Publish a checkpoint only after a stable arm candidate is observed."""
    archive = _arm_archive(arm)
    submission_path = archive / "pilot/submission.json"
    records_path = archive / "pilot/records.json"
    try:
        sub_stat = submission_path.stat()
        rec_stat = records_path.stat()
        mark = (int(sub_stat.st_ino), int(sub_stat.st_size), int(sub_stat.st_mtime_ns),
                int(rec_stat.st_ino), int(rec_stat.st_size), int(rec_stat.st_mtime_ns))
    except OSError:
        return None
    if _LAST_FILE_MARKS.get(arm) == mark:
        return None
    candidate = coherent_candidate(submission_path, records_path)
    if candidate is None:
        return None
    plan = _read(CONTROL / "bundle/PLAN.json")
    plan = plan if isinstance(plan, dict) else {}
    challenges = _read(CONTROL / "bundle/challenges.json")
    challenges = challenges if isinstance(challenges, dict) else {}
    task_ids = [str(task_id) for task_id in
                (plan.get("task_ids") or list(challenges))]
    solutions = _read(ROOT / "data/arc-agi-2_training_solutions.json")
    solutions = solutions if isinstance(solutions, dict) else {}
    score = score_candidate(candidate["submission"], task_ids, challenges,
                            solutions, candidate["records"])
    receipt = publish_checkpoint(archive / "prediction_checkpoints", candidate,
                                score, _started_unix(archive))
    _LAST_FILE_MARKS[arm] = mark
    return receipt


def _visual_manifest(archive: Path) -> dict[str, Any]:
    """Summarize synced root-board PNGs without copying them into status."""
    manifests: list[dict[str, Any]] = []
    # Images are intentionally pulled by the narrow _sync() include list.
    # Avoid walking an absent or queued archive.
    if not archive.is_dir():
        return {"available": False, "manifest_count": 0, "png_count": 0,
                "png_bytes": 0, "verified": False, "reason": "arm not synced"}
    for path in sorted(archive.glob("pilot/scratch/scratch_*/root-board-images/manifest.json")):
        try:
            raw = path.read_bytes()
            manifest = json.loads(raw.decode("utf-8"))
            panels = manifest.get("panels") if isinstance(manifest, dict) else None
            if not isinstance(panels, list):
                continue
            png_count = 0
            png_bytes = 0
            verified = True
            for panel in panels:
                name = panel.get("name") if isinstance(panel, dict) else None
                if not isinstance(name, str) or Path(name).name != name:
                    verified = False
                    continue
                png = path.parent / name
                if not png.is_file():
                    verified = False
                    continue
                data = png.read_bytes()
                png_count += 1
                png_bytes += len(data)
                if (not data.startswith(b"\x89PNG\r\n\x1a\n")
                        or hashlib.sha256(data).hexdigest() != panel.get("sha256")):
                    verified = False
            manifests.append({
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "image_count": len(panels),
                "png_count": png_count,
                "png_bytes": png_bytes,
                "verified": verified,
                "query_outputs_present": manifest.get("query_outputs_present"),
            })
        except (OSError, UnicodeDecodeError, ValueError, TypeError):
            continue
    return {
        "available": bool(manifests),
        "manifest_count": len(manifests),
        "png_count": sum(item["png_count"] for item in manifests),
        "png_bytes": sum(item["png_bytes"] for item in manifests),
        "verified": bool(manifests) and all(item["verified"] for item in manifests),
        "manifests": manifests,
    }


def _snapshot_arm(arm: str) -> dict[str, Any]:
    """Reuse the audited training projection for one arm."""
    archive = _arm_archive(arm)
    # The existing training observer is parameterized through module globals.
    # This process is single-threaded, so sequentially switching its archive
    # is deterministic and keeps the established row/detail schema intact.
    previous = (training_observer.ROOT, training_observer.CONTROL,
                training_observer.ARCHIVE)
    training_observer.ROOT = ROOT
    training_observer.CONTROL = CONTROL
    training_observer.ARCHIVE = archive
    try:
        live = training_observer.snapshot()
    finally:
        training_observer.ROOT, training_observer.CONTROL, training_observer.ARCHIVE = previous
    # The shared native pipeline omits compaction usage from task records.
    # Completion alone cannot establish exact whole-run accounting.
    from observe_opencode_rlm_summary_pair_training15 import _mark_active_tokens_lower_bound
    live = _mark_active_tokens_lower_bound(live, unmetered_compaction=True)
    plan = _read(CONTROL / "bundle/PLAN.json")
    plan = plan if isinstance(plan, dict) else {}
    visual = _visual_manifest(archive)
    checkpoint = checkpoint_curve(archive / "prediction_checkpoints")
    score = checkpoint.get("latest") or {}
    vision = arm == "images"
    rows = []
    for row in live.get("rows") or []:
        value = dict(row)
        value["arm"] = arm
        value["vision"] = vision
        rows.append(value)
    completed_queries = sum(int(row.get("completed_queries") or 0) for row in rows)
    expected_queries = sum(int(row.get("query_count") or 0) for row in rows)
    live.update({
        "run": "rlmvision",
        "run_id": CONTROL.name,
        "arm": arm,
        "vision": vision,
        "title": f"PUBLIC TRAINING · RLM matched {'images' if vision else 'text'} arm · 27B · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "training_only": True,
        "labels_used_only_host_side": True,
        "provenance": (
            "PUBLIC TRAINING · matched RLM text/image arm from the same frozen 15-task panel; "
            f"board images {'enabled' if vision else 'disabled'}. Both arms use the same model, "
            "seed, concurrency, context, and helper policy. Training equivalents are scored "
            "only on this workstation; no public-evaluation labels or query outputs are sent remotely."
        ),
        "variant": f"Matched modality arm: {'images' if vision else 'text'}",
        "rows": rows,
        "expected_queries": expected_queries,
        "completed_queries": completed_queries,
        "prediction_checkpoints": checkpoint,
        "full_denominator_training_top1_points": score.get("full_denominator_top1_points"),
        "full_denominator_training_top2_points": score.get("full_denominator_top2_points"),
        "full_denominator_training_top1_rate": score.get("full_denominator_top1_rate"),
        "full_denominator_training_top2_rate": score.get("full_denominator_top2_rate"),
        "checkpoint_score_status": score.get("score_status"),
        "visual_manifest": visual,
        "source": {
            **(live.get("source") or {}),
            "kind": "arc2_public_training",
            "task_count": len(plan.get("task_ids") or []),
            "task_ids": [str(task_id) for task_id in (plan.get("task_ids") or [])],
            "challenge_sha256": plan.get("challenge_sha256"),
            "query_outputs_on_remote": False,
            "query_labels_used_only_host_side": True,
            "arm": arm,
            "vision": vision,
            "matched_pair": CONTROL.name,
        },
    })
    return live


def snapshot() -> dict[str, Any]:
    arms = [_snapshot_arm(arm) for arm in ARMS]
    statuses = [str(arm.get("status") or "queued") for arm in arms]
    if all(status == "complete" for status in statuses):
        status = "complete"
    elif any(status == "running" for status in statuses):
        status = "running"
    elif any(status == "unfinished" for status in statuses):
        status = "unfinished"
    elif any(status == "failed" for status in statuses):
        status = "failed"
    elif any(status == "complete" for status in statuses):
        status = "running"
    else:
        status = "queued"
    plan = _read(CONTROL / "bundle/PLAN.json")
    plan = plan if isinstance(plan, dict) else {}
    task_ids = [str(task_id) for task_id in (plan.get("task_ids") or [])]
    query_count = sum(len((_read(CONTROL / "bundle/challenges.json").get(task_id) or {}).get("test") or [])
                      for task_id in task_ids)
    flat_rows = [row for arm in arms for row in arm.get("rows") or []]
    return {
        "schema_version": "opencode-rlm-vision-pair-training15-dashboard-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "rlmvision",
        "run_id": CONTROL.name,
        "title": "PUBLIC TRAINING · RLM matched text vs images · Qwen3.8-27B · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"},
                  "final": status in {"complete", "unfinished", "failed"}},
        "model": plan.get("model"),
        "variant": "Matched text/image modality pair",
        "concurrency": plan.get("concurrency"),
        "expected_tasks": len(task_ids),
        "completed_tasks": {arm["arm"]: arm.get("completed_tasks", 0) for arm in arms},
        "expected_queries": query_count,
        "completed_queries": {arm["arm"]: arm.get("completed_queries", 0) for arm in arms},
        "arms": arms,
        "rows": flat_rows,
        "checkpoint_summaries": {arm["arm"]: arm.get("prediction_checkpoints") for arm in arms},
        "source": {
            "kind": "arc2_public_training",
            "selection": plan.get("source"),
            "task_count": len(task_ids),
            "query_count": query_count,
            "task_ids": task_ids,
            "challenge_sha256": plan.get("challenge_sha256"),
            "query_outputs_on_remote": False,
            "query_labels_used_only_host_side": True,
            "solutions_in_generation_bundle": False,
            "archive_root": str(ARCHIVE),
            "remote_run_root": REMOTE.split(":", 1)[1].rstrip("/") if ":" in REMOTE else REMOTE,
            "arms": [{"name": name, "vision": name == "images"} for name in ARMS],
            "matched_settings": plan.get("matched_settings"),
        },
        "provenance": (
            "PUBLIC TRAINING · matched text/image RLM pair on the frozen 15-task panel. "
            "Only board image delivery differs; model/server settings and seed are matched. "
            "Training top-1/top-2 equivalents and prediction checkpoints are computed on this "
            "workstation. This panel is not public-evaluation evidence."
        ),
        "training_only": True,
        "labels_used_only_host_side": True,
        "exploratory": True,
        "promotion_status": "not_promoted",
        "observation": {
            "arms": {arm["arm"]: arm.get("observation") for arm in arms},
            "records_available": {arm["arm"]: arm.get("observation", {}).get("records_available", 0)
                                  for arm in arms},
        },
    }


def write_snapshot(payload: dict[str, Any]) -> None:
    destination = CONTROL / "LIVE_STATUS.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _sync(*, final: bool = False) -> None:
    del final
    command = ["rsync", "-a", "--timeout=30", "-e", SSH_OPTIONS,
               "--exclude=scratch/", "--exclude=http_capture/"]
    subprocess.run(command + [REMOTE, str(ARCHIVE) + "/"], check=True, timeout=120)
    # Keep the visual audit artifacts narrow: only deterministic PNGs and
    # their manifests, plus the per-task RLM journals used by the table.
    remote_host, remote_root = REMOTE.split(":", 1)
    for arm in ARMS:
        # The controller creates the arm directory only after the predecessor
        # has completed.  Probe that directory read-only so a normal queued
        # interval does not become a noisy rsync error or an observer failure.
        probe = subprocess.run(
            [*shlex.split(SSH_OPTIONS), remote_host, "test", "-d",
             f"{remote_root.rstrip('/')}/{arm}"],
            check=False, timeout=30,
        )
        if probe.returncode != 0:
            continue
        source = f"{REMOTE}{arm}/"
        destination = ARCHIVE / arm
        journal_command = [
            "rsync", "-a", "--prune-empty-dirs", "--ignore-missing-args",
            "--timeout=30", "-e", SSH_OPTIONS,
            "--include=pilot/", "--include=pilot/scratch/",
            "--include=pilot/scratch/scratch_*/",
            "--include=pilot/scratch/scratch_*/rlm_calls.jsonl",
            "--include=pilot/scratch/scratch_*/training_repl_journal.jsonl",
            "--include=pilot/scratch/scratch_*/root-board-images/",
            "--include=pilot/scratch/scratch_*/root-board-images/*.png",
            "--include=pilot/scratch/scratch_*/root-board-images/manifest.json",
            "--exclude=*",
        ]
        subprocess.run(journal_command + [source, str(destination) + "/"],
                       check=True, timeout=120)


def main() -> None:
    if not Path("/media/jcole75/8T").is_mount():
        raise RuntimeError("8T is not mounted")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    deadline = (time.monotonic() + OBSERVATION_SECONDS
                if OBSERVATION_SECONDS is not None else None)
    while deadline is None or time.monotonic() < deadline:
        try:
            _sync()
            for arm in ARMS:
                _score_arm(arm)
            payload = snapshot()
            write_snapshot(payload)
            print(json.dumps({"time": payload["generated_utc"],
                              "status": payload["status"],
                              "arms": {arm["arm"]: arm.get("status")
                                       for arm in payload["arms"]}}), flush=True)
            if all((arm.get("observation") or {}).get("terminal_marker")
                   for arm in payload["arms"]):
                _sync(final=True)
                for arm in ARMS:
                    _score_arm(arm)
                write_snapshot(snapshot())
                return
        except (subprocess.SubprocessError, OSError, ValueError, TypeError) as exc:
            payload = snapshot()
            payload["observation_error"] = f"{type(exc).__name__}: {exc}"
            payload["observation_error_utc"] = datetime.now(timezone.utc).isoformat()
            write_snapshot(payload)
            print(json.dumps({"observation_error": str(exc),
                              "status": payload["status"]}), flush=True)
        time.sleep(30)
    # This branch is reachable only when a test or an operator explicitly
    # supplies a finite observation window.  The production observer keeps
    # waiting until both remote arms publish terminal markers.
    payload = snapshot()
    payload["observation_error"] = "Observation window exhausted; remote termination is unknown"
    write_snapshot(payload)
    raise RuntimeError("Observation window exhausted; do not infer remote termination")


if __name__ == "__main__":
    main()
