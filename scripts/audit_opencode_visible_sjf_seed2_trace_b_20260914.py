#!/usr/bin/env python3
"""Audit the lexicographic tail of the visible-SJF seed-2 trace archive.

The detailed readers live in the challenge-order tail auditor.  This wrapper
reuses those readers with the visible-SJF archive and a missing-artifact
placeholder for tasks censored before admission.  It writes a visible-SJF
coverage receipt and a bounded Markdown report; no sealed SQLite source is
opened and no raw prompt, response, label, prediction, or score is emitted.
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path("/home/jcole75/arc2026")
RUN = "opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1"
ARCH = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN}_capture_archive"
PREP = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN}_prepared/bundle/PLAN.json"
HTTP = ARCH / "http_capture"
SCRATCH = ARCH / "scratch_all30"
SQLITE = ARCH / "sqlite_all30"
OUT = ROOT / "docs/experiments"
REPORT = OUT / "opencode_visible_sjf_seed2_trace_b_20260914.md"
COVERAGE = OUT / "opencode_visible_sjf_seed2_trace_b_20260914.coverage.json"
ARCHIVE_RECEIPT = OUT / "opencode_visible_sjf_seed2_trace_archive_20260914.md"


def load_auditor():
    path = ROOT / "scripts/audit_opencode_challenge_seed2_trace_b_20260914.py"
    spec = importlib.util.spec_from_file_location("seed2_tail_auditor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing_sqlite(module, task_id: str) -> dict[str, Any]:
    """Return an explicit censored placeholder without touching SQLite."""
    source_dir = SQLITE / f"scratch_{task_id}" / ".local/share/opencode"
    return {
        "task_id": task_id,
        "missing_artifact": True,
        "source_directory": str(source_dir),
        "sealed_manifest_files": [],
        "source_files": [],
        "copy_hash_matches": False,
        "integrity_check": "missing_artifact",
        "sqlite_source_opened": False,
        "sqlite_copy_opened": False,
        "sessions": [],
        "session_ids": [],
        "message_rows": 0,
        "message_role_counts": {},
        "message_tokens": {},
        "message_finish_counts": {},
        "part_rows": 0,
        "part_type_counts": {},
        "text_parts": 0,
        "reasoning_parts": [],
        "tool_counts": {},
        "tool_errors": 0,
        "tests_py": [],
        "writes_or_edits": [],
        "event_table_counts": {},
        "part_time": {"first": None, "last": None},
        "query_copy_policy": "no SQLite source present; no source or copy opened",
    }


def render_report(receipt: dict[str, Any]) -> str:
    selection = receipt["selection"]
    provenance = receipt["provenance"]
    archive = receipt["archive_reconciliation"]
    http = receipt["http"]
    budget = receipt["terminal_budget"]
    records = receipt["records"]
    missing_all = receipt["censoring"]["archive_missing_task_ids"]
    missing_assigned = receipt["censoring"]["assigned_missing_task_ids"]
    ids = selection["computed_last15"]
    lines = [
        "# Seed-2 visible-SJF trace audit: lexicographic tail",
        "",
        "This is a bounded, read-only audit of the lexicographically last 15 task IDs from the frozen 30-task panel. It is disjoint from the visible-SJF first-tail audit and does not make a score, hidden-test, or promotion claim.",
        "",
        f"The run is `{RUN}`. The selected IDs, in lexicographic order, are:",
        "",
        "`" + "`, `".join(ids) + "`",
        "",
        f"The machine-readable receipt is `{COVERAGE}`. It retains per-request hashes, forwarded-request hashes, observed response hashes, per-event-file hashes, sequential SQLite row digests, reasoning chunk hashes, helper lifecycle hashes, generated-code hashes, and reduced host training checks.",
        "",
        "## Frozen provenance and label boundary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Model | {provenance.get('model')} (`{provenance.get('model_id')}`) |",
        f"| Context / output limits | {provenance.get('context_size')} / {provenance.get('output_limit')} tokens |",
        f"| Concurrency / policy | c{provenance.get('concurrency')} / visible-size SJF |",
        f"| Model seed / task-order seed | {provenance.get('seed')} / {provenance.get('task_order_seed')} |",
        f"| Challenge SHA-256 | `{provenance.get('challenge_sha256')}` |",
        f"| Frozen plan SHA-256 | `{provenance.get('plan_sha256')}` |",
        f"| External budget | {provenance.get('external_budget_seconds')} seconds |",
        "",
        "The audit read training-side reasoning and agent-issued training checks only. Query gold labels, query predictions, query scores, and solver-feedback bodies were not read. No remote, source, active, or archived run state was modified.",
        "",
        f"The terminal run is budget-censored: `actual_elapsed_seconds={budget.get('actual_elapsed_seconds')}`, `reason={budget.get('reason')}`, `natural_completion={budget.get('natural_completion')}`, and `terminal_marker_observed={budget.get('terminal_marker_observed')}`. This report therefore describes trace coverage and final-source state only.",
        "",
        "## Archive integrity and SQLite handling",
        "",
        f"The read-only capture archive is `{ARCH}`. The archive-wide missing IDs are `{', '.join(missing_all)}`. The assigned tail contains `{', '.join(missing_assigned)}`; `62593bfd` is the third archive-wide missing ID and lies in the disjoint first lexicographic tail. These are censored never-admitted artifact gaps, not failed or unsolvable tasks.",
        "",
        "| Manifest | Bytes covered | Manifest SHA-256 |",
        "|---|---:|---|",
        f"| HTTP capture | {archive.get('http_selected_files')} files / {archive.get('http_selected_bytes')} bytes | `{archive.get('http_manifest_sha256')}` |",
        f"| Scratch archive | {archive.get('scratch_selected_files')} selected files / {archive.get('scratch_selected_bytes')} bytes | `{archive.get('scratch_manifest_sha256')}` |",
        f"| SQLite archive | {archive.get('sqlite_selected_files')} selected files / {archive.get('sqlite_selected_bytes')} bytes | `{archive.get('sqlite_manifest_sha256')}` |",
        "",
        "The sealed `opencode.db`, `opencode.db-wal`, and `opencode.db-shm` files were never opened in place, including read-only mode. Each present selected triple was hash checked against the sealed manifest, copied to a disposable writable temporary directory, queried in deterministic order, integrity checked, and discarded. Missing-task placeholders performed no SQLite access. The receipt records the source hashes and copy policy.",
        "",
        "The scratch inventory excludes runtime home/cache/config and other excluded recursive directories; the separate SQLite archive supplies the `.local` database triples. This is an archive-scope limit, not evidence that excluded paths were empty.",
        "",
        "## Joined HTTP coverage and truncation boundary",
        "",
        f"All `{http.get('archive_requests')}` archived HTTP request directories were read sequentially. Rows were joined to the selected tail by exact persisted root session ID and by exact helper prompt hash from `rlm_calls.jsonl`. The selected tail has `{http.get('joined_rows')}` joined rows: `{http.get('joined_root_rows')}` root and `{http.get('joined_helper_rows')}` helper. Of these, `{http.get('joined_complete_rows')}` have complete result bodies, `{http.get('joined_partial_prefix_rows')}` have only observed response prefixes, and `{http.get('joined_missing_result_rows')}` have no result receipt. Prefixes are never treated as complete turns.",
        "",
        "Request body, forwarded request body, result, and response content are represented by hashes and bounded metadata in the coverage receipt. Partial prefixes and missing result receipts remain explicit gaps.",
        "",
        "## Sequential trace totals",
        "",
        f"Across the `{len(records)}` selected task slots, the audit read `{receipt['aggregate'].get('messages', 0)}` persisted messages, `{receipt['aggregate'].get('parts', 0)}` persisted parts, `{receipt['aggregate'].get('events', 0)}` deduplicated event rows, `{receipt['aggregate'].get('reasoning_bytes', 0)}` reasoning bytes, `{receipt['aggregate'].get('tool_calls', 0)}` event-derived tool calls, and `{receipt['aggregate'].get('writes', 0)}` observed writes/edits. The event pass found `{receipt['scratch'].get('unique_event_count', 0)}` unique event contents across `{sum(len(row.get('event_occurrences', [])) for row in records)}` occurrences.",
        "",
        "| Task | Artifacts | HTTP complete / partial / missing | Events | Reasoning parts / bytes | Direct model tests | Host final rows | Final solver bytes / SHA-256 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in records:
        task = row["task_id"]
        if not row.get("scratch_present"):
            lines.append(f"| `{task}` | missing scratch/SQLite; censored never-admitted artifact | 0 / 0 / 0 | — | — | no artifact | 0 | — |")
            continue
        sqlite = row.get("sqlite") or {}
        event = row.get("event_aggregate") or {}
        direct = row.get("direct_model_facing_tests") or {}
        final = (row.get("generated_code") or {}).get("final_solver") or {}
        final_text = f"{final.get('bytes')} / `{str(final.get('sha256'))[:16]}`" if final else "missing"
        test_text = str(direct.get("unique_count", 0))
        host_count = len(row.get("host_final_training_checks") or [])
        lines.append(
            f"| `{task}` | scratch+SQLite | {row['http'].get('complete', 0)} / {row['http'].get('partial_prefix', 0)} / {row['http'].get('missing_result', 0)} | {event.get('events', 0)} | {len(sqlite.get('reasoning_parts', []))} / {sum(int(p.get('digest', {}).get('bytes', 0)) for p in sqlite.get('reasoning_parts', []))} | {test_text} | {host_count} | {final_text}{' (stub)' if final.get('stub_not_implemented') else ''} |"
        )
    lines += [
        "",
        "## Model-facing tests versus host final checks",
        "",
        "Direct `tests.py` calls are model-facing training-only diagnostics retained from event and persisted tool rows. Host final checks are separate harness metadata from `records.json`; their booleans and generated-source hashes are retained with prediction, label, score, and feedback-body fields omitted. A host `training_verified` flag is not substituted for a saved model-facing verifier output.",
        "",
        "The selected tail may contain host-side final rows without a captured direct test, and direct test failures do not by themselves describe query behavior. The coverage receipt preserves both layers independently.",
        "",
        "## Censoring and scope limits",
        "",
        f"Archive manifests report three never-admitted IDs overall: `{', '.join(missing_all)}`. Two are in this tail (`{', '.join(missing_assigned)}`); the remaining `62593bfd` is outside this assigned tail. Missing scratch, SQLite, and completed records are therefore recorded as censoring at the visible-SJF budget cutoff.",
        "",
        "Incomplete HTTP responses, absent result receipts, unclosed event steps, missing `solver_done.json`, duplicate event-file content, and excluded runtime directories remain explicit evidence gaps. No promotion, solver-quality, score, or completion claim follows from this audit.",
        "",
        f"Report: `{REPORT}`  ",
        f"Coverage: `{COVERAGE}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    module = load_auditor()
    plan = json.loads(PREP.read_text())
    all_ids = list(plan.get("task_ids") or [])
    assigned = sorted(all_ids)[-15:]
    if len(all_ids) != 30 or len(set(all_ids)) != 30 or len(assigned) != 15:
        raise RuntimeError("frozen panel is not 30 unique task IDs")

    module.RUN = RUN
    module.ARCH = ARCH
    module.PREP = PREP
    module.HTTP = HTTP
    module.SCRATCH = SCRATCH
    module.SQLITE = SQLITE
    module.OUT = Path(tempfile.mkdtemp(prefix="visible-sjf-seed2-audit-"))
    module.ASSIGNED = assigned
    original_sqlite_task = module.sqlite_task

    def safe_sqlite_task(task_id: str):
        source_dir = SQLITE / f"scratch_{task_id}" / ".local/share/opencode"
        if not source_dir.is_dir() or not (source_dir / "opencode.db").is_file():
            return missing_sqlite(module, task_id)
        return original_sqlite_task(task_id)

    module.sqlite_task = safe_sqlite_task
    module.main()
    temp_coverage = module.OUT / "opencode_challenge_seed2_trace_b_20260914.coverage.json"
    receipt = json.loads(temp_coverage.read_text())

    scratch_manifest = json.loads((ARCH / "SCRATCH_SHA256_MANIFEST.json").read_text())
    sqlite_manifest = json.loads((ARCH / "SQLITE_SHA256_MANIFEST.json").read_text())
    http_manifest = json.loads((ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json").read_text())
    archive_missing = sorted(set(scratch_manifest.get("missing_task_ids", [])) | set(sqlite_manifest.get("missing_task_ids", [])))
    selected_prefixes = tuple(f"scratch_{task_id}/" for task_id in assigned)
    scratch_selected = [row for row in scratch_manifest.get("files", []) if str(row.get("path", "")).startswith(selected_prefixes)]
    sqlite_selected = [row for row in sqlite_manifest.get("files", []) if str(row.get("path", "")).startswith(selected_prefixes)]
    receipt["schema"] = "opencode-visible-sjf-seed2-trace-audit-b-v1"
    receipt["generated_utc"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    receipt["run_id"] = RUN
    receipt["report_path"] = str(REPORT)
    receipt["coverage_path"] = str(COVERAGE)
    receipt["assigned_task_ids"] = assigned
    receipt["selection"] = {
        "method": "lexicographically sorted frozen PLAN task_ids, positions 16-30",
        "all_task_count": len(all_ids),
        "all_task_ids_sha256": module.sha_bytes(module.canonical(all_ids).encode()),
        "plan_task_order": all_ids,
        "computed_last15": assigned,
        "disjoint_with": "opencode_visible_sjf_seed2_trace_a_20260914",
    }
    receipt["provenance"].update({
        "archive_resolution_receipt": str(ARCHIVE_RECEIPT),
        "plan": str(PREP),
        "plan_sha256": module.sha(PREP),
        "archive": str(ARCH),
        "scratch_archive": str(SCRATCH),
        "sqlite_archive": str(SQLITE),
        "http_archive": str(HTTP),
        "eval_root": str(ROOT / "eval_out" / RUN),
        "source_remote_run": plan.get("remote_output"),
        "job_order": plan.get("job_order"),
    })
    receipt["archive_reconciliation"] = {
        "archive_missing_task_ids": archive_missing,
        "scratch_selected_files": len(scratch_selected),
        "scratch_selected_bytes": sum(int(row.get("size", 0)) for row in scratch_selected),
        "scratch_manifest_matches": receipt.get("archive_reconciliation", {}).get("scratch_manifest_matches"),
        "scratch_manifest_sha256": module.sha(ARCH / "SCRATCH_SHA256_MANIFEST.json"),
        "sqlite_selected_files": len(sqlite_selected),
        "sqlite_selected_bytes": sum(int(row.get("size", 0)) for row in sqlite_selected),
        "sqlite_manifest_matches": receipt.get("archive_reconciliation", {}).get("sqlite_manifest_matches"),
        "sqlite_manifest_sha256": module.sha(ARCH / "SQLITE_SHA256_MANIFEST.json"),
        "sqlite_integrity_values": receipt.get("archive_reconciliation", {}).get("sqlite_integrity_values", []),
        "http_selected_files": int(http_manifest.get("file_count", 0)),
        "http_selected_bytes": int(http_manifest.get("total_bytes", 0)),
        "http_manifest_sha256": module.sha(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json"),
    }
    receipt["censoring"] = {
        "archive_missing_task_ids": archive_missing,
        "assigned_missing_task_ids": [task_id for task_id in assigned if task_id in archive_missing],
        "outside_assigned_tail_missing_task_ids": [task_id for task_id in archive_missing if task_id not in assigned],
        "semantics": "Missing scratch/SQLite/completed records at the budget cutoff are censored never-admitted artifact gaps, not failed or unsolvable tasks.",
    }
    receipt["scope_limits"] = {
        "query_gold_labels_read": False,
        "query_predictions_read": False,
        "query_scores_read": False,
        "solver_feedback_bodies_read": False,
        "remote_or_active_state_modified": False,
        "sealed_sqlite_opened": False,
        "sqlite_access_mode": "writable disposable copy only",
        "host_check_scope": "host final training booleans and source hashes only; prediction, label, score, and feedback bodies omitted",
    }
    for row in receipt["records"]:
        if row["task_id"] in archive_missing:
            row["status"] = "never_admitted_censored_missing_artifact"
        else:
            row["status"] = "captured"

    OUT.mkdir(parents=True, exist_ok=True)
    COVERAGE.write_text(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    REPORT.write_text(render_report(receipt))
    print(json.dumps({
        "report": str(REPORT),
        "coverage": str(COVERAGE),
        "tasks": len(assigned),
        "captured": sum(bool(row.get("scratch_present")) for row in receipt["records"]),
        "assigned_missing_censored": receipt["censoring"]["assigned_missing_task_ids"],
        "archive_missing": archive_missing,
        "http_joined": receipt["http"]["joined_rows"],
        "root": receipt["http"]["joined_root_rows"],
        "helper": receipt["http"]["joined_helper_rows"],
        "complete": receipt["http"]["joined_complete_rows"],
        "partial": receipt["http"]["joined_partial_prefix_rows"],
        "missing": receipt["http"]["joined_missing_result_rows"],
        "unique_events": receipt["scratch"]["unique_event_count"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
