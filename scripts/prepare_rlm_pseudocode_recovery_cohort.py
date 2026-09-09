#!/usr/bin/env python3
"""Freeze a separate coder cohort from a terminal teacher panel.

Never repairs or promotes the original failed panel. Eligibility uses only
natural completion, protocol integrity and the published pseudocode artifact.
Excluded tasks retain zero contribution on the original evaluation denominator.
This command starts no models and reads no solutions.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

if __package__:
    from scripts import run_opencode_rlm_pseudocode_teacher_panel as teacher_panel
    from scripts.opencode_rlm_pseudocode_handoff import (
        HandoffError, _checked_panel, build_handoff, canonical_json,
        sha256_bytes, write_handoff,
    )
else:
    import run_opencode_rlm_pseudocode_teacher_panel as teacher_panel
    from opencode_rlm_pseudocode_handoff import (
        HandoffError, _checked_panel, build_handoff, canonical_json,
        sha256_bytes, write_handoff,
    )


def read_regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise HandoffError(f"expected regular source file: {path}")
    return path.read_bytes()


def inspect_cohort(panel_path: Path, teacher_output: Path, expected_panel_sha256: str):
    raw = read_regular(panel_path)
    panel = _checked_panel(json.loads(raw))
    digest = sha256_bytes(raw)
    if digest != expected_panel_sha256:
        raise HandoffError("original panel digest mismatch")
    final_raw = read_regular(teacher_output / "panel_result.json")
    records_raw = read_regular(teacher_output / "records.json")
    final, record_file = json.loads(final_raw), json.loads(records_raw)
    records = record_file.get("tasks", {})
    if final.get("status") not in {"complete", "failed"} or set(records) != set(panel):
        raise HandoffError("teacher panel is not fully terminal")
    for metadata in (final, record_file):
        if metadata.get("panel_sha256") != digest or metadata.get("task_count") != len(panel):
            raise HandoffError("teacher metadata differs from original panel")
        if any(metadata.get(key) is not False for key in ("query_labels_deployed", "query_outputs_available")):
            raise HandoffError("teacher label-safety metadata missing or false")
        finished = metadata.get("teacher_tasks_finished_unix")
        if not isinstance(finished, (int, float)) or not math.isfinite(finished) or finished <= 0:
            raise HandoffError("teacher tasks have no terminal timestamp")
    included, excluded = {}, {}
    for task_id in sorted(panel):
        result = records[task_id].get("result") or {}
        finished = result.get("finished_unix")
        if (result.get("status") not in {"complete", "failed"}
                or not isinstance(finished, (int, float)) or not math.isfinite(finished)
                or finished <= 0 or finished > final["teacher_tasks_finished_unix"]):
            raise HandoffError(f"task {task_id} is not terminal")
        if any(result.get(key) is not False for key in ("query_labels_deployed", "query_outputs_available")):
            raise HandoffError(f"task {task_id} has unsafe label provenance")
        try:
            included.update(teacher_panel._require_complete_teacher_results(
                teacher_output, {task_id: panel[task_id]}, {task_id: records[task_id]}))
        except HandoffError as exc:
            excluded[task_id] = str(exc)
    if not included:
        raise HandoffError("no protocol-clean published handoffs")
    return raw, panel, records, included, excluded, {
        "original_panel_sha256": digest,
        "teacher_panel_result_sha256": sha256_bytes(final_raw),
        "teacher_records_sha256": sha256_bytes(records_raw),
        "teacher_panel_started_unix": final["panel_started_unix"],
        "teacher_tasks_finished_unix": final["teacher_tasks_finished_unix"],
    }


def prepare(args):
    original, panel, records, text, excluded, provenance = inspect_cohort(
        args.challenges, args.teacher_output, args.panel_sha256)
    for task_id in text:
        settings = json.loads(read_regular(args.teacher_output / task_id / "settings.json"))
        if (settings.get("model_id") != args.teacher_model_id
                or settings.get("base_url") != args.teacher_endpoint
                or settings.get("seed") != args.seed):
            raise HandoffError("teacher identity differs from frozen task settings")
    subset = canonical_json({key: panel[key] for key in sorted(text)})
    teacher_provenance = teacher_panel._provenance(
        args.teacher_output, {key: records[key] for key in text}, args.teacher_output / "records.json")
    handoff = build_handoff(
        subset, text, teacher_model_family=args.teacher_model_family,
        teacher_model_id=args.teacher_model_id, teacher_endpoint=args.teacher_endpoint,
        seed=args.seed, query_inputs_visible_to_teacher=True, **teacher_provenance)
    receipt = {
        "schema": "opencode-pseudocode-recovery-cohort-v1",
        "status": "prepared_not_run", "source": provenance,
        "included_task_ids": sorted(text), "excluded_task_reasons": excluded,
        "original_task_denominator": len(panel), "coder_cohort_tasks": len(text),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "cohort_panel_sha256": sha256_bytes(subset),
        "selection_policy": "natural completion, protocol-clean validated pseudocode only; no score or difficulty selection",
        "official_equivalent_policy": "host scorer must retain original task denominator; excluded tasks contribute zero; task score averages its query correctness",
        "runtime_policy": "charge full original teacher startup-inclusive clock to each arm, plus each coder startup/run; teacher panel timestamps alone omit model startup",
        "matched_comparison_policy": "both coders consume exactly the same frozen cohort and handoff; conditional cohort scores must be separately labeled",
        "query_labels_deployed": False, "query_outputs_available": False,
        "modifies_original_run": False, "starts_model_server": False,
    }
    output = args.output.resolve()
    if output == args.teacher_output.resolve() or args.teacher_output.resolve() in output.parents:
        raise HandoffError("recovery output must be separate from original teacher run")
    output.mkdir(parents=True, exist_ok=False)
    (output / "original_challenges.json").write_bytes(original)
    (output / "challenges.json").write_bytes(subset)
    receipt["handoff_sha256"] = write_handoff(output / "handoff.json", handoff)
    (output / "RECOVERY_COHORT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("challenges", "teacher-output", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("panel-sha256", "teacher-model-family", "teacher-model-id", "teacher-endpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    print(json.dumps(prepare(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
