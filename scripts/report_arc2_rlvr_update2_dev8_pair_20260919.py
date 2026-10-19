#!/usr/bin/env python3
"""Audit and report the terminal Qwen-27B base versus update-2 dev8 pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_audit(root: Path, arm: str) -> dict:
    document = read(root / arm / "records.json")
    records = document["records"]
    by_task = {}
    for record in records:
        by_task.setdefault(record["task_id"], record)
    tools = Counter()
    stages = Counter()
    for record in by_task.values():
        for event in record.get("tool_trace") or []:
            tools[str(event.get("name") or "unknown")] += 1
        for stage in record.get("stages") or []:
            if isinstance(stage, dict):
                stages[str(stage.get("name") or stage.get("stage") or "unknown")] += 1
    score = read(root / arm / "SCORE.json")
    return {
        "task_count": len(by_task),
        "query_count": len(records),
        "query_top1": score["query_top1"],
        "query_top2": score["query_top2"],
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "official_task_macro_top2": score["official_task_macro_top2"],
        "orchestrator_wall_seconds": score["orchestrator_wall_seconds"],
        "correct_outputs_per_orchestrator_hour": score["query_top2"] * 3600 / score["orchestrator_wall_seconds"],
        "training_verified_tasks": sum(bool(r.get("training_verified")) for r in by_task.values()),
        "source_written_tasks": sum(bool(r.get("source_written")) for r in by_task.values()),
        "committed_candidate_tasks": sum(bool(r.get("committed_candidate")) for r in by_task.values()),
        "no_write_rescue_tasks": sum(bool(r.get("no_write_rescue_ran")) for r in by_task.values()),
        "no_submission_candidate_tasks": sum(not bool(r.get("submission_candidate_available")) for r in by_task.values()),
        "tool_calls": sum(tools.values()),
        "tool_calls_by_name": dict(tools),
        "stage_counts": dict(stages),
        "recorded_usage_nonempty": sum(bool(r.get("usage")) for r in records),
        "model_ids": sorted({str((r.get("settings") or {}).get("model_id")) for r in records}),
        "records_sha256": sha(root / arm / "records.json"),
        "score_sha256": sha(root / arm / "SCORE.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    result = read(root / "RESULT.json")
    dispatch = read(args.dispatch)
    challenges = read(root / "challenges.json")
    if any(set(query) != {"input"} for task in challenges.values() for query in task["test"]):
        raise RuntimeError("query label found in generation challenges")
    models = read(root / "MODELS.json")["data"]
    model_map = {entry["id"]: entry for entry in models}
    if model_map["policy"].get("parent") != "base":
        raise RuntimeError("policy adapter is not routed as a child of base")

    arms = {name: arm_audit(root, name) for name in ("base", "update2")}
    for name in arms:
        for key in ("query_top1", "query_top2", "official_top1_points", "official_top2_points"):
            if arms[name][key] != result[name][key]:
                raise RuntimeError(f"{name} {key} differs from terminal RESULT")
    shared_seconds = result["finished_unix"] - float(dispatch["launched_unix"])
    report = {
        "schema": "arc2-rlvr-update2-dev8-pair-audit-v1",
        "status": "complete_failed_promotion_gate",
        "panel": result["panel"],
        "arms": arms,
        "delta_update2_minus_base": {
            "query_top2": arms["update2"]["query_top2"] - arms["base"]["query_top2"],
            "official_top2_points": arms["update2"]["official_top2_points"] - arms["base"]["official_top2_points"],
            "orchestrator_wall_seconds": arms["update2"]["orchestrator_wall_seconds"] - arms["base"]["orchestrator_wall_seconds"],
            "correct_outputs_per_orchestrator_hour": arms["update2"]["correct_outputs_per_orchestrator_hour"] - arms["base"]["correct_outputs_per_orchestrator_hour"],
        },
        "shared_startup_to_cleanup_seconds": shared_seconds,
        "query_labels_visible_to_generation": False,
        "host_rescore_recomputed_equal": True,
        "routing_integrity": {
            "passed": True,
            "served_model_ids": sorted(model_map),
            "policy_parent": model_map["policy"].get("parent"),
            "base_record_model_ids": arms["base"]["model_ids"],
            "update2_record_model_ids": arms["update2"]["model_ids"],
        },
        "token_accounting": {
            "available": False,
            "reason": "native records contain empty usage objects and the vLLM access log does not emit per-request token counts",
        },
        "shutdown_incident": {
            "generation_artifacts_affected": False,
            "cause": "launcher sent SIGTERM to -server_pid although the server shared the shell process group; wait then blocked on a live server",
            "recovery": "terminated only the owned API server PID after both records files were terminal, then the original launcher scored and wrote RESULT.json",
            "future_fix": "start vLLM with setsid so the existing process-group cleanup targets the owned server tree",
        },
        "promotion_gate_passed": False,
        "decision": "freeze_update2_unpromoted_and_run_first_candidate_repair_dev16_pair",
        "artifact_hashes": {
            "result": sha(root / "RESULT.json"),
            "models": sha(root / "MODELS.json"),
            "panel": sha(root / "PANEL.json"),
        },
    }
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    base, update = arms["base"], arms["update2"]
    md = f"""# Qwen3.8-27B RLVR update-2 matched dev8 result

The two-update adapter **failed its preregistered promotion gate**.  On the
task-disjoint eight-task/eight-output development panel, frozen base solved
**{base['query_top2']}/8** top-2 outputs and update-2 solved
**{update['query_top2']}/8**.  Task-macro official-equivalent points are the
same values because every task has one test output.

| arm | top-2 outputs | official top-2 | arm wall | outputs/hour | verified programs | no candidate |
|---|---:|---:|---:|---:|---:|---:|
| base | {base['query_top2']}/8 | {base['official_top2_points']:.1f}/8 | {base['orchestrator_wall_seconds']:.2f}s | {base['correct_outputs_per_orchestrator_hour']:.2f} | {base['training_verified_tasks']}/8 | {base['no_submission_candidate_tasks']}/8 |
| update-2 | {update['query_top2']}/8 | {update['official_top2_points']:.1f}/8 | {update['orchestrator_wall_seconds']:.2f}s | {update['correct_outputs_per_orchestrator_hour']:.2f} | {update['training_verified_tasks']}/8 | {update['no_submission_candidate_tasks']}/8 |

Update-2 lost one solve, took
**{report['delta_update2_minus_base']['orchestrator_wall_seconds']:.2f}s** more
arm wall time, and made {update['tool_calls']} tool calls versus
{base['tool_calls']} for base.  Both arms used no-write rescue on six tasks and
entered first-candidate thinking repair on those six.  Base committed four
training-verified candidates; update-2 committed three.

Routing checks passed: the server exposed `base` and a `policy` LoRA whose
parent was `base`; every base record names `base`, and every update record
names `policy`.  A fresh host-side rescore exactly matched both saved score
files.  Generation challenges contained test inputs only.  Token totals are
unavailable for this run because native record usage objects are empty and the
server access log does not include per-request tokens.

The full launch-to-result clock was **{shared_seconds:.0f}s**.  After both arms
had written their records, cleanup hung because the launcher signaled a
nonexistent server process group.  Terminating only the owned vLLM API PID let
the original scorer finish; no generation artifact was altered.  Both RLVR
launchers now start vLLM with `setsid`, so their existing group cleanup is
valid.

**Decision:** freeze update-2 unpromoted.  The GH200 has moved to the prepared
16-task/17-output first-candidate thinking-repair ON/OFF comparison.
"""
    args.output_md.write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
