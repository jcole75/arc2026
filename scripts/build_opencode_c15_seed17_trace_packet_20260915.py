#!/usr/bin/env python3
"""Build a result-withheld, content-complete packet for the frozen seed-17 trace sample."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_selection_20260915.json"
OUT = ROOT / "docs/experiments/pro_reviews/20260915_allocation_seed17_source_review"
RUNS = {
    "challenge": {
        "root": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1",
        "bundle": Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1_prepared/bundle"),
    },
    "random": {
        "root": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1",
        "bundle": Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1_prepared/bundle"),
    },
}
SOURCE_FILES = [
    "PLAN.json",
    "SHA256SUMS",
    "task_order_manifest.json",
    "scripts/run_nvarc_opencode_fallback.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/opencode_shared_dispatch.py",
    "scripts/opencode_shared_slots.py",
    "scripts/arc_training_repl.py",
    "scripts/arc_rlm_support.py",
    "src/modules/opencode_arc_runner.py",
    "src/modules/nvarc_opencode_ensemble.py",
    "src/modules/opencode_arc_efficiency.py",
]
KEEP = [
    "prompt", "reasoning", "content", "tool_trace", "stages",
    "solver_source_initial", "solver_source_final", "host_execution_feedback",
    "settings", "rlm", "code_delivery", "audit", "seconds", "error",
    "source_written", "training_verified", "training_ok_final",
    "no_write_rescue_ran", "no_write_rescue_training_ok_immediate",
    "runtime_recovery_ran", "terminal_artifact_recovery_ran",
    "final_candidate_generation", "code_candidates_initial",
    "attempt_1_source", "attempt_2_source", "committed_candidate",
    "submission_candidate_available",
]


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def canonical_trace(record: dict) -> bytes:
    return json.dumps({k: record.get(k) for k in KEEP}, sort_keys=True, separators=(",", ":")).encode()


def main() -> None:
    selection = json.loads(SELECTION.read_text())
    assert selection["status"] == "selection_frozen_before_selected_trace_content_review"
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "traces").mkdir(parents=True)
    (OUT / "sources").mkdir()

    manifest = {
        "schema": "opencode-c15-result-withheld-source-review-packet-v1",
        "status": "packet_built_not_yet_reviewed",
        "selection_path": str(SELECTION),
        "selection_sha256": digest(SELECTION),
        "host_scores_included": False,
        "query_labels_included": False,
        "prior_reviewer_narratives_included": False,
        "arms": {},
        "selected_task_ids": selection["selected_task_ids"],
    }
    for arm, spec in RUNS.items():
        records_path = spec["root"] / "text/pilot/records.json"
        payload = json.loads(records_path.read_text())
        order = json.loads((spec["bundle"] / "task_order_manifest.json").read_text())["task_ids"]
        by_task: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        for idx, record in enumerate(payload["records"]):
            by_task[record["task_id"]].append((idx, record))
        arm_meta = {
            "records_path": str(records_path),
            "records_sha256": digest(records_path),
            "available": {},
            "sources": {},
        }
        for task_id in selection["selected_task_ids"]:
            rows = by_task.get(task_id, [])
            if not rows:
                arm_meta["available"][task_id] = {
                    "available": False,
                    "order_index_zero_based": order.index(task_id),
                    "gap": "no returned record; trajectory censored or never admitted before cutoff",
                }
                continue
            groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
            for idx, record in rows:
                groups[digest_bytes(canonical_trace(record))].append((idx, record))
            written = []
            for group_no, (trace_sha, members) in enumerate(sorted(groups.items()), 1):
                representative = members[0][1]
                out_record = {
                    "arm": arm,
                    "task_id": task_id,
                    "order_index_zero_based": order.index(task_id),
                    "records_indexes": [idx for idx, _ in members],
                    "test_indexes": [record.get("test_index") for _, record in members],
                    "deduplicated_exact_trace_count": len(members),
                    "trace_sha256": trace_sha,
                    "trace": {k: representative.get(k) for k in KEEP},
                }
                out_path = OUT / "traces" / f"{arm}__{task_id}__{group_no}.json"
                out_path.write_text(json.dumps(out_record, indent=2, sort_keys=True) + "\n")
                written.append({"path": str(out_path.relative_to(OUT)), "sha256": digest(out_path)})
            arm_meta["available"][task_id] = {
                "available": True,
                "record_count": len(rows),
                "unique_trace_count": len(groups),
                "files": written,
            }
        for rel in SOURCE_FILES:
            src = spec["bundle"] / rel
            if not src.is_file():
                arm_meta["sources"][rel] = {"available": False}
                continue
            dst = OUT / "sources" / f"{arm}__{rel.replace('/', '__')}"
            shutil.copyfile(src, dst)
            arm_meta["sources"][rel] = {
                "available": True,
                "path": str(dst.relative_to(OUT)),
                "sha256": digest(dst),
            }
        for rel in ("text/command.json", "SYSTEM_PROMPT.json"):
            src = spec["root"] / rel
            dst = OUT / "sources" / f"{arm}__{rel.replace('/', '__')}"
            shutil.copyfile(src, dst)
            arm_meta["sources"][rel] = {
                "available": True,
                "path": str(dst.relative_to(OUT)),
                "sha256": digest(dst),
            }
        manifest["arms"][arm] = arm_meta

    prompt = """# Source-first review request

Audit this bounded six-task comparison sample without using host scores or query labels.
Read every available unique trace file fully, including the exact task prompt,
chronological reasoning/tool calls/tool outputs, source versions, and training-verifier
feedback. Inspect the included caller and harness sources where needed.

For each actionable finding report: exact evidence; frequency and denominator in the
available selected traces; observed fact versus mechanism hypothesis; plausible
alternatives; measured cost or explicit unknown; smallest general intervention; and a
falsifying experiment. Pay particular attention to wasted repeated observations,
unnecessary verifier reruns, rescue-stage behavior, loop/stall signatures, context use,
and whether ordering changes which task types return inside the fixed clock. Declare
all missing/censored arm-task trajectories. Do not infer solve correctness or recommend
a policy from the withheld outcomes. Prioritize at most three changes likely to improve
official correct outputs per startup-through-cleanup hour.
"""
    (OUT / "review_prompt.md").write_text(prompt)
    manifest["review_prompt_sha256"] = digest(OUT / "review_prompt.md")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(OUT / "manifest.json")
    for arm, meta in manifest["arms"].items():
        print(arm, {task: row["available"] for task, row in meta["available"].items()})


if __name__ == "__main__":
    main()
