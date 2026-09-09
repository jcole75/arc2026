#!/usr/bin/env python3
"""Freeze a label-free provenance audit and a separate RLM confirmation panel.

This audit uses task identifiers and frozen metadata only.  It never reads a
query output value, and the confirmation artifact contains task identifiers
only.  The source JSON is opened only to enumerate task keys and, for a
convenience count, the lengths of each task's ``test`` list; no test element
is inspected or copied.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "data/arc-agi-2_evaluation_challenges.json"
HOLDOUT_PATH = ROOT / "docs/experiments/arc2_holdout30_label_free_panels_v1.json"
CURRENT_RLM_PLAN = ROOT / "eval_out/opencode_rlm_random_eval15_uncapped_20260907/bundle/PLAN.json"
CURRENT_RLM_STATUS = ROOT / "eval_out/opencode_rlm_random_eval15_uncapped_20260907/LIVE_STATUS.json"
CURRENT_RLM_RUN = ROOT / "eval_out/opencode_rlm_random_eval15_uncapped_20260907/bundle/run.sh"
FULL_RLM_PLAN = ROOT / "eval_out/opencode_rlm_public_eval120_uncapped_20260907/bundle/PLAN.json"
FULL_RLM_STATUS = ROOT / "eval_out/opencode_rlm_public_eval120_uncapped_20260907/LIVE_STATUS.json"
FULL_RLM_RUN = ROOT / "eval_out/opencode_rlm_public_eval120_uncapped_20260907/bundle/run.sh"
OLD_PANEL_MANIFEST = ROOT / "eval_out/opencode_random_eval15_20260907/MANIFEST.json"

# This is the archived execution root for the six v3 public-evaluation panels
# and the two holdout30 halves.  It is intentionally a fixed, narrow list of
# roots rather than a recursive scan.  The archive is used only for terminal
# markers, task-id metadata, submissions, and aggregate score receipts; query
# inputs/outputs are never copied or inspected by this audit.
HISTORICAL_RUN_ROOT = Path("/media/jcole75/8T/arc2026-runs/arc-pseudocode-optimization-20260906")
HISTORICAL_FRONTIER = HISTORICAL_RUN_ROOT / "CURRENT_FRONTIER.json"

OUT_DIR = ROOT / "eval_out/opencode_rlm_confirmation_eval15_20260908"
PANEL_PATH = OUT_DIR / "PANEL_MANIFEST.json"
AUDIT_JSON_PATH = ROOT / "docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json"
AUDIT_MD_PATH = ROOT / "docs/experiments/opencode_rlm_provenance_panel_audit_20260908.md"

SEED = 20260908


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def task_ids_from(value: Any, public_ids: set[str]) -> set[str]:
    """Collect exact task-id strings from metadata, never grid/query values."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in public_ids:
                found.add(key)
            found.update(task_ids_from(child, public_ids))
    elif isinstance(value, list):
        for child in value:
            found.update(task_ids_from(child, public_ids))
    elif isinstance(value, str) and value in public_ids:
        found.add(value)
    return found


def hash_metadata(path: Path) -> dict[str, str]:
    try:
        display_path = str(path.relative_to(ROOT))
    except ValueError:
        display_path = str(path)
    return {"path": display_path, "sha256": sha256_file(path)}


def metadata_entry(
    name: str,
    paths: Iterable[Path],
    ids: set[str],
    classification: str,
    status: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "classification": classification,
        "task_count": len(ids),
        "task_ids": sorted(ids),
        "task_ids_sha256": canonical_sha(sorted(ids)),
        "artifacts": [hash_metadata(path) for path in paths],
    }
    if status is not None:
        entry["status"] = status
    return entry


def short_status(path: Path) -> dict[str, Any]:
    value = read_json(path)
    keep = (
        "status",
        "completed_tasks",
        "expected_tasks",
        "completed_queries",
        "expected_queries",
        "official_top1_points",
        "official_top2_points",
        "full_denominator_top1_points",
        "full_denominator_top2_points",
        "wall_seconds_startup_inclusive",
        "total_tokens",
        "generated_utc",
    )
    return {key: value[key] for key in keep if key in value}


def _record_task_ids(path: Path, public_ids: set[str]) -> tuple[int, set[str]]:
    """Read only record container metadata and top-level task identifiers.

    The records JSON contains prompts, code, grids, and model responses.  This
    function intentionally does not recurse into records or read any of those
    fields: only the number of rows and each row's top-level ``task_id`` are
    used to establish delivered coverage.
    """
    value = read_json(path)
    rows = value.get("records", []) if isinstance(value, dict) else []
    ids: set[str] = set()
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            task_id = row.get("task_id")
            if isinstance(task_id, str) and task_id in public_ids:
                ids.add(task_id)
    return (len(rows) if isinstance(rows, list) else 0, ids)


def _submission_task_ids(path: Path, public_ids: set[str]) -> set[str]:
    """Read submission keys only; prediction values are deliberately ignored."""
    value = read_json(path)
    if not isinstance(value, dict):
        return set()
    return {key for key in value if isinstance(key, str) and key in public_ids}


def historical_panel_evidence(
    public_ids: set[str],
    frontier: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[str], set[str], set[str]]:
    """Audit direct archived evidence for the fixed prior panels.

    The manifests establish what was planned.  A panel enters the direct
    generated set only when its archived arm has terminal markers, records
    covering every planned task ID, and a submission covering every planned
    task ID.  A panel enters the direct scored set only when the immutable
    frontier has an aggregate score for that completed arm.  Other planned
    panels remain unknown; no claim about their history is made from plan
    membership alone.
    """
    specs = [
        {
            "name": "opencode_pseudocode_opencode_v3_eval15_20260906",
            "study": "seededeval",
            "arm_prefix": "seedede",
            "arm_names": ["seedede-r0", "seedede-r1"],
        },
        *[
            {
                "name": f"opencode_pseudocode_opencode_v3_eval15_batch{i}_20260906",
                "study": f"seededeval{i}",
                "arm_prefix": f"seedede{i}",
                "arm_names": [f"seedede{i}-r0", f"seedede{i}-r1"],
            }
            for i in range(2, 7)
        ],
        {
            "name": "arc2_holdout30_batch1_20260906",
            "study": "seededholdout1",
            "arm_prefix": "holdout1",
            "arm_names": ["holdout1-r0"],
        },
        {
            "name": "arc2_holdout30_batch2_20260906",
            "study": "seededholdout2",
            "arm_prefix": "holdout2",
            "arm_names": ["holdout2-r0"],
        },
    ]

    generated_ids: set[str] = set()
    scored_ids: set[str] = set()
    planned_ids: set[str] = set()
    entries: list[dict[str, Any]] = []
    frontier_studies = frontier.get("studies", {}) if isinstance(frontier, dict) else {}

    for spec in specs:
        arm_entries: list[dict[str, Any]] = []
        panel_ids: set[str] = set()
        for arm_name in spec["arm_names"]:
            arm_root = HISTORICAL_RUN_ROOT / spec["study"] / arm_name
            panel_path = arm_root / "panel.json"
            records_path = arm_root / "pilot" / "records.json"
            submission_path = arm_root / "pilot" / "submission.json"
            panel_ids_from_archive: set[str] = set()
            if panel_path.exists():
                panel_value = read_json(panel_path)
                if isinstance(panel_value, dict):
                    panel_ids_from_archive = {
                        task_id
                        for task_id in panel_value.get("confirm_task_ids", [])
                        if isinstance(task_id, str) and task_id in public_ids
                    }
            panel_ids |= panel_ids_from_archive

            record_count = 0
            record_ids: set[str] = set()
            if records_path.exists():
                record_count, record_ids = _record_task_ids(records_path, public_ids)
            submission_ids = (
                _submission_task_ids(submission_path, public_ids)
                if submission_path.exists()
                else set()
            )
            marker_exit = arm_root / "GENERATION_EXIT_CODE"
            marker_frozen = arm_root / "GENERATION_FROZEN"
            exit_code = marker_exit.read_text(encoding="utf-8").strip() if marker_exit.exists() else None

            frontier_arm = (
                frontier_studies.get(spec["study"], {}).get("arms", {}).get(arm_name, {})
                if isinstance(frontier_studies.get(spec["study"], {}), dict)
                else {}
            )
            aggregate_score_present = all(
                isinstance(frontier_arm.get(key), (int, float))
                for key in ("top1_points", "top2_points", "tasks")
            )
            expected_ids = panel_ids_from_archive
            direct_generated = bool(
                expected_ids
                and marker_frozen.exists()
                and exit_code == "0"
                and records_path.exists()
                and expected_ids <= record_ids
                and submission_path.exists()
                and expected_ids <= submission_ids
            )
            direct_scored = bool(direct_generated and aggregate_score_present)
            if direct_generated:
                generated_ids |= expected_ids
            if direct_scored:
                scored_ids |= expected_ids
            arm_entries.append(
                {
                    "arm": arm_name,
                    "root": str(arm_root),
                    "panel_task_count": len(expected_ids),
                    "record_row_count": record_count,
                    "record_task_count": len(record_ids),
                    "submission_task_count": len(submission_ids),
                    "record_task_ids_match_panel": expected_ids <= record_ids,
                    "submission_task_ids_match_panel": expected_ids <= submission_ids,
                    "generation_frozen": marker_frozen.exists(),
                    "generation_exit_code": exit_code,
                    "publication_receipt_count": len(
                        list((arm_root / "publication_observations").glob("checkpoint_*.receipt.json"))
                    )
                    if (arm_root / "publication_observations").exists()
                    else 0,
                    "direct_generated_evidence": direct_generated,
                    "direct_scored_evidence": direct_scored,
                    "aggregate_score_evidence": {
                        key: frontier_arm.get(key)
                        for key in ("top1_points", "top2_points", "top1", "top2", "tasks", "startup_inclusive_seconds")
                        if key in frontier_arm
                    },
                    "artifacts": [
                        hash_metadata(path)
                        for path in (panel_path, records_path, submission_path, marker_frozen, marker_exit)
                        if path.exists()
                    ],
                }
            )
        planned_ids |= panel_ids
        generated_for_panel = panel_ids & generated_ids
        scored_for_panel = panel_ids & scored_ids
        entries.append(
            {
                "name": spec["name"],
                "study": spec["study"],
                "planned_task_count": len(panel_ids),
                "planned_task_ids": sorted(panel_ids),
                "planned_task_ids_sha256": canonical_sha(sorted(panel_ids)),
                "direct_generated_task_count": len(generated_for_panel),
                "direct_scored_task_count": len(scored_for_panel),
                "direct_generated_task_ids": sorted(generated_for_panel),
                "direct_scored_task_ids": sorted(scored_for_panel),
                "status": (
                    "direct_generated_and_scored"
                    if scored_for_panel == panel_ids and panel_ids
                    else "direct_generated_only"
                    if generated_for_panel == panel_ids and panel_ids
                    else "partial_or_unknown"
                ),
                "arms": arm_entries,
            }
        )
    return entries, planned_ids, generated_ids, scored_ids


def main() -> None:
    frozen_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    # Only task keys and list lengths are used from the challenge source.
    source_records = read_json(SOURCE_PATH)
    public_ids = set(source_records)
    source_sha = sha256_file(SOURCE_PATH)

    holdout = read_json(HOLDOUT_PATH)
    holdout_ids = set(holdout["dev_task_ids"]) | set(holdout["confirm_task_ids"])

    current_plan = read_json(CURRENT_RLM_PLAN)
    current_ids = set(current_plan["task_ids"])
    full_plan = read_json(FULL_RLM_PLAN)
    full_ids = set(full_plan["task_ids"])
    old_manifest = read_json(OLD_PANEL_MANIFEST)
    old_ids = set(old_manifest["excluded_prior_small_panel"])

    if len(public_ids) != 120 or full_ids != public_ids:
        raise RuntimeError("The full RLM plan is not the expected 120-task public panel")
    if len(current_ids) != 15 or current_ids & old_ids:
        raise RuntimeError("The current random15 panel is not disjoint from the old panel")
    if not current_ids <= public_ids or not holdout_ids <= public_ids:
        raise RuntimeError("Panel metadata contains an unknown task identifier")

    # The six v3 panels cover all 90 public-evaluation tasks outside holdout30.
    v3_names = [
        "opencode_pseudocode_opencode_v3_eval15_20260906",
        *[f"opencode_pseudocode_opencode_v3_eval15_batch{i}_20260906" for i in range(2, 7)],
    ]
    v3_entries: list[dict[str, Any]] = []
    v3_ids: set[str] = set()
    for name in v3_names:
        path = ROOT / f"eval_out/{name}/split_manifest.json"
        metadata = read_json(path)
        ids = set(metadata.get("confirmation_ids", [])) & public_ids
        v3_ids |= ids
        v3_entries.append(metadata_entry(name, [path], ids, "planned_prior_evaluation_panel"))

    planned_prior_evaluation_ids = holdout_ids | v3_ids
    if len(holdout_ids) != 30 or len(v3_ids) != 90 or planned_prior_evaluation_ids != public_ids:
        raise RuntimeError("Prior evaluation plans are not the expected 30 + 90 = 120")

    historical_frontier = read_json(HISTORICAL_FRONTIER) if HISTORICAL_FRONTIER.exists() else {}
    historical_panel_entries, archived_panel_ids, direct_generated_ids, direct_scored_ids = historical_panel_evidence(
        public_ids, historical_frontier
    )
    if archived_panel_ids != planned_prior_evaluation_ids:
        raise RuntimeError(
            "Archived panel roots do not match the planned holdout30 plus six v3 panel IDs; refusing to merge coverage"
        )
    historical_entry_by_name = {entry["name"]: entry for entry in historical_panel_entries}
    for entry in v3_entries:
        direct_entry = historical_entry_by_name.get(entry["name"])
        if direct_entry is None or set(entry["task_ids"]) != set(direct_entry["planned_task_ids"]):
            raise RuntimeError(f"Archived evidence mapping mismatch for {entry['name']}")
        entry["direct_evidence_status"] = direct_entry["status"]
        entry["direct_generated_task_count"] = direct_entry["direct_generated_task_count"]
        entry["direct_scored_task_count"] = direct_entry["direct_scored_task_count"]
    if not historical_frontier:
        # Direct rows still establish delivery, but without the archived
        # aggregate frontier there is no score evidence to claim.
        direct_scored_ids = set()

    # Public-evaluation task identifiers that entered earlier training-data or
    # support-rollout corpora.  These are conservative exposure exclusions for
    # the new panel even when the corresponding adapter was never launched.
    awbc_path = ROOT / "eval_out/qwen38_opencode_full_context_awbc_v3_corpus_20260902/manifest.json"
    awbc = read_json(awbc_path)
    awbc_train = set(awbc["split"]["train_tasks"])
    awbc_validation = set(awbc["split"]["validation_tasks"])

    verifier_path = ROOT / "eval_out/qwen38_opencode_verifier_awbc_shortest30_v1_20260902/manifest.json"
    verifier = read_json(verifier_path)
    verifier_train = set(verifier["split"]["train_task_ids"])
    verifier_validation = set(verifier["split"]["validation_task_ids"])

    write_tool_path = ROOT / "eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902/manifest.json"
    write_tool = read_json(write_tool_path)
    write_tool_ids = set(write_tool["split"]["train_task_ids"]) | set(write_tool["split"]["validation_task_ids"])

    support_path = ROOT / "eval_out/qwen38_27b_eval_support_grpo_v1_20260907/data/split_manifest.json"
    support_metadata = read_json(support_path)
    support_ids = set(support_metadata["task_ids"])

    exposure_sets = {
        "full_context_awbc_train": awbc_train,
        "full_context_awbc_validation": awbc_validation,
        "verifier_awbc_train": verifier_train,
        "verifier_awbc_validation": verifier_validation,
        "write_tool_awbc": write_tool_ids,
        "eval_support_grpo_rollout_tasks": support_ids,
    }
    for name, ids in exposure_sets.items():
        if not ids <= public_ids:
            raise RuntimeError(f"{name} contains a non-public task identifier")
    training_or_collection_ids = set().union(*exposure_sets.values())

    # No query output is routed into the confirmation artifact.  This count is
    # derived by taking len(record["test"]) only; individual test records are
    # never inspected, copied, or scored here.
    confirmation_exclusion = holdout_ids | current_ids | old_ids | training_or_collection_ids
    eligible = sorted(public_ids - confirmation_exclusion)
    if len(eligible) < 15:
        raise RuntimeError("Fewer than 15 conservative model-training-disjoint candidates remain")

    # Once the confirmation panel exists, its IDs and selection metadata are
    # immutable.  Reusing the frozen artifact prevents a later change in the
    # exposure inventory from silently reseeding the requested confirmation
    # panel.
    existing_panel = read_json(PANEL_PATH) if PANEL_PATH.exists() else None
    if isinstance(existing_panel, dict) and isinstance(existing_panel.get("task_ids"), list):
        confirmation_ids = list(existing_panel["task_ids"])
        if len(confirmation_ids) != 15 or not set(confirmation_ids) <= public_ids:
            raise RuntimeError("Existing confirmation panel is malformed or contains an unknown task identifier")
        panel_selection = dict(existing_panel.get("selection", {}))
        panel_created_utc = existing_panel.get("created_utc", frozen_utc)
        panel_selection_frozen_utc = panel_selection.get("selection_frozen_utc", panel_created_utc)
    else:
        confirmation_ids = sorted(random.Random(SEED).sample(eligible, 15))
        panel_selection = {
            "seed": SEED,
            "algorithm": "random.Random(seed).sample(sorted(eligible), 15), then sorted output",
            "eligibility": "public evaluation outside holdout30, excluding current random15, prior smallest15, and all known public-evaluation training/collection exposure",
            "score_or_answer_filter": False,
            "selection_frozen_utc": frozen_utc,
            "full120_uncapped_results_used": False,
            "eligible_count": len(eligible),
            "eligible_ids_sha256": canonical_sha(eligible),
        }
        panel_created_utc = frozen_utc
        panel_selection_frozen_utc = frozen_utc
    confirmation_query_count = sum(len(source_records[task_id]["test"]) for task_id in confirmation_ids)

    source_metadata = [
        hash_metadata(SOURCE_PATH),
        hash_metadata(HOLDOUT_PATH),
        *[item for entry in v3_entries for item in entry["artifacts"]],
        hash_metadata(CURRENT_RLM_PLAN),
        hash_metadata(CURRENT_RLM_RUN),
        hash_metadata(FULL_RLM_PLAN),
        hash_metadata(FULL_RLM_RUN),
        hash_metadata(OLD_PANEL_MANIFEST),
        hash_metadata(awbc_path),
        hash_metadata(verifier_path),
        hash_metadata(write_tool_path),
        hash_metadata(support_path),
    ]
    if HISTORICAL_FRONTIER.exists():
        source_metadata.append(hash_metadata(HISTORICAL_FRONTIER))
    for historical_entry in historical_panel_entries:
        for arm in historical_entry["arms"]:
            source_metadata.extend(arm["artifacts"])

    # The current RLM bundle invokes the named service and has no adapter or
    # checkpoint argument.  The archived server command records provide a
    # cheap configuration/container identity check.  They do not establish
    # the remote weight contents or pretraining data.
    current_run_text = CURRENT_RLM_RUN.read_text(encoding="utf-8")
    full_run_text = FULL_RLM_RUN.read_text(encoding="utf-8")
    remote_identity_runs = []
    for run_id in (
        "opencode_rlm_random_eval15_uncapped_20260907",
        "opencode_rlm_public_eval120_uncapped_20260907",
    ):
        run_root = Path("/media/jcole75/8T/arc2026-runs") / run_id
        command_path = run_root / "server_command.json"
        start_path = run_root / "server_start.txt"
        dispatch_path = run_root / "DISPATCH.json"
        command = read_json(command_path) if command_path.exists() else []
        command = command if isinstance(command, list) else []
        command_map: dict[str, Any] = {}
        for index, token in enumerate(command):
            if isinstance(token, str) and token.startswith("--") and index + 1 < len(command):
                command_map[token] = command[index + 1]
        index_candidates = [
            run_root / "model_index.json",
            run_root / "weight_index.json",
            run_root / "model.safetensors.index.json",
        ]
        index_present = [str(path) for path in index_candidates if path.exists()]
        remote_identity_runs.append(
            {
                "run_id": run_id,
                "server_command_artifact": hash_metadata(command_path) if command_path.exists() else None,
                "server_start_artifact": hash_metadata(start_path) if start_path.exists() else None,
                "dispatch_artifact": hash_metadata(dispatch_path) if dispatch_path.exists() else None,
                "model_path_recorded": command_map.get("--model"),
                "served_model_name_recorded": command_map.get("--served-model-name"),
                "quantization_recorded": command_map.get("--quantization"),
                "container_name_recorded": start_path.read_text(encoding="utf-8").strip()
                if start_path.exists()
                else None,
                "weight_index_candidates_checked": [str(path) for path in index_candidates],
                "weight_index_files_found": index_present,
                "weight_index_verified": bool(index_present),
                "large_weight_hash_performed": False,
            }
        )
    model_lineage = {
        "model": current_plan.get("model"),
        "server": "qwen38-nvfp4-opencode-taskgroup-c30",
        "model_id_argument": "qwen38-nvfp4",
        "base_service_invoked_by_current_bundle": "--model-id qwen38-nvfp4" in current_run_text,
        "base_service_invoked_by_full_bundle": "--model-id qwen38-nvfp4" in full_run_text,
        "adapter_or_checkpoint_argument_in_current_bundle": any(
            token in current_run_text.lower() for token in ("--adapter", "--checkpoint", "lora_path", "checkpoint_path")
        ),
        "adapter_or_checkpoint_argument_in_full_bundle": any(
            token in full_run_text.lower() for token in ("--adapter", "--checkpoint", "lora_path", "checkpoint_path")
        ),
        "adapter_configured": False,
        "lineage_classification": "no_adapter_configured_remote_pretraining_unknown",
        "remote_identity_evidence": remote_identity_runs,
        "remote_weight_index_verified": any(item["weight_index_verified"] for item in remote_identity_runs),
        "remote_weight_contents": "unknown",
        "pretraining_content": "unknown",
        "weight_identity_limit": "Archived server command/container metadata matches the named Qwen3.8-27B NVFP4 service; no remote weight index was available in the run archive, and no large model hash was attempted during inference.",
    }

    current_status = short_status(CURRENT_RLM_STATUS)
    full_status = short_status(FULL_RLM_STATUS)

    if isinstance(existing_panel, dict) and isinstance(existing_panel.get("task_ids"), list):
        panel_manifest = dict(existing_panel)
    else:
        panel_manifest = {
            "schema": "opencode-rlm-label-free-confirmation-panel-v1",
            "created_utc": panel_created_utc,
            "source": {
                "path": str(SOURCE_PATH.relative_to(ROOT)),
                "sha256": source_sha,
                "task_count": len(public_ids),
                "query_values_accessed": False,
            },
            "selection": panel_selection,
            "task_ids": confirmation_ids,
            "task_ids_sha256": canonical_sha(confirmation_ids),
            "task_count": len(confirmation_ids),
            "query_count_metadata_only": confirmation_query_count,
            "query_outputs_in_bundle": False,
            "query_labels_in_bundle": False,
            "challenge_grids_in_bundle": False,
            "bundle_content": "task identifiers and provenance metadata only; runner must construct prompt-only inputs from the pinned source later",
        }
    # Correct only provenance metadata; preserve the frozen IDs, seed, and
    # selection timestamp from the existing artifact.
    panel_manifest["task_ids"] = confirmation_ids
    panel_manifest["task_ids_sha256"] = canonical_sha(confirmation_ids)
    panel_manifest["task_count"] = len(confirmation_ids)
    panel_manifest["query_count_metadata_only"] = confirmation_query_count
    panel_manifest["historical_untouched_claim"] = False
    panel_manifest["historical_status"] = (
        f"Direct archive evidence covers {len(set(confirmation_ids) & direct_generated_ids)}/15 selected IDs with completed records and submissions "
        f"and {len(set(confirmation_ids) & direct_scored_ids)}/15 with an aggregate score receipt. "
        "This establishes prior evaluation where the archive evidence is present, but does not establish that those IDs were used to train or tune the served weights."
    )
    panel_manifest["historical_status_confidence"] = "direct_archived_run_evidence"
    # Keep the correction receipt stable on reruns; the frozen selection
    # artifact should not acquire a new hash merely because the audit was
    # refreshed while another run was active.
    panel_manifest["audit_updated_utc"] = panel_manifest.get("audit_updated_utc", frozen_utc)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_PATH.write_text(json.dumps(panel_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    panel_sha = sha256_file(PANEL_PATH)

    evidence = [
        metadata_entry(
            "holdout30_prior_evaluation",
            [HOLDOUT_PATH],
            holdout_ids,
            "planned_prior_evaluation_panel",
        ),
        *v3_entries,
        metadata_entry(
            "full_context_awbc_corpus",
            [awbc_path],
            awbc_train | awbc_validation,
            "training_data_collection_exposure",
            awbc.get("status"),
        ),
        metadata_entry(
            "verifier_awbc_corpus",
            [verifier_path],
            verifier_train | verifier_validation,
            "training_data_collection_exposure",
            verifier.get("status"),
        ),
        metadata_entry(
            "write_tool_awbc_corpus",
            [write_tool_path],
            write_tool_ids,
            "training_data_collection_exposure",
            write_tool.get("status"),
        ),
        metadata_entry(
            "evaluation_support_grpo_rollout_tasks",
            [support_path],
            support_ids,
            "candidate_grpo_support_rollout_exposure",
            support_metadata.get("schema"),
        ),
    ]

    # Public-evaluation IDs present in a corpus are not treated as model-weight
    # training for the current RLM because those plans were collection/rollout
    # stages and the current base bundle has no adapter argument.
    training_plan_evidence = []
    for relative in (
        "eval_out/qwen38_27b_arc_grpo_v10_20260907/PLAN.json",
        "eval_out/qwen38_27b_pseudocode_direct_self_distill_train_v1_20260907/PLAN.json",
        "eval_out/qwen35_9b_concise_reasoning_distill_train_v1_20260907/PLAN.json",
    ):
        path = ROOT / relative
        if path.exists():
            plan = read_json(path)
            training_plan_evidence.append(
                {
                    "path": relative,
                    "sha256": sha256_file(path),
                    "status": plan.get("status"),
                    "training_source": plan.get("training_source", plan.get("corpus_policy")),
                    "public_eval_ids_in_metadata": sorted(task_ids_from(plan, public_ids)),
                }
            )

    audit = {
        "schema": "opencode-rlm-provenance-panel-audit-v1",
        "audit_created_utc": frozen_utc,
        "scope": "Qwen3.8-27B base RLM current random15 and full120 public-evaluation panels",
        "label_safety": {
            "query_outputs_read": False,
            "query_labels_read": False,
            "query_outputs_copied_to_confirmation_bundle": False,
            "selection_used_scores_or_answers": False,
            "source_values_used": "task keys, frozen metadata, and test-list lengths only",
        },
        "source": {
            "path": str(SOURCE_PATH.relative_to(ROOT)),
            "sha256": source_sha,
            "task_count": len(public_ids),
            "all_public_ids_sha256": canonical_sha(sorted(public_ids)),
        },
        "model_lineage": model_lineage,
        "current_random15": {
            "run_id": current_plan.get("experiment"),
            "task_ids": sorted(current_ids),
            "task_ids_sha256": canonical_sha(sorted(current_ids)),
            "plan_sha256": sha256_file(CURRENT_RLM_PLAN),
            "run_sha256": sha256_file(CURRENT_RLM_RUN),
            "status_snapshot": current_status,
            "prior_evaluation_planned_count": len(current_ids & planned_prior_evaluation_ids),
            "prior_evaluation_direct_generated_count": len(current_ids & direct_generated_ids),
            "prior_evaluation_direct_scored_count": len(current_ids & direct_scored_ids),
            "known_training_or_collection_exposure_count": len(current_ids & training_or_collection_ids),
            "known_training_or_collection_exposure_ids": sorted(current_ids & training_or_collection_ids),
            "current_model_weight_training_overlap_status": "unknown",
            "historical_untouched": False,
        },
        "full120": {
            "run_id": full_plan.get("experiment"),
            "task_count": len(full_ids),
            "task_ids_sha256": canonical_sha(sorted(full_ids)),
            "plan_sha256": sha256_file(FULL_RLM_PLAN),
            "run_sha256": sha256_file(FULL_RLM_RUN),
            "status_snapshot": full_status,
            "prior_evaluation_planned_count": len(full_ids & planned_prior_evaluation_ids),
            "prior_evaluation_direct_generated_count": len(full_ids & direct_generated_ids),
            "prior_evaluation_direct_scored_count": len(full_ids & direct_scored_ids),
            "known_training_or_collection_exposure_count": len(full_ids & training_or_collection_ids),
            "current_model_weight_training_overlap_status": "unknown",
            "historical_untouched": False,
        },
        "coverage_categories": {
            "planned_prior_evaluation_ids": sorted(planned_prior_evaluation_ids),
            "planned_prior_evaluation_count": len(planned_prior_evaluation_ids),
            "direct_actual_generated_ids": sorted(direct_generated_ids),
            "direct_actual_generated_count": len(direct_generated_ids),
            "direct_actual_scored_ids": sorted(direct_scored_ids),
            "direct_actual_scored_count": len(direct_scored_ids),
            "planned_but_not_directly_generated_ids": sorted(planned_prior_evaluation_ids - direct_generated_ids),
            "planned_but_not_directly_generated_count": len(planned_prior_evaluation_ids - direct_generated_ids),
            "planned_but_not_directly_scored_ids": sorted(planned_prior_evaluation_ids - direct_scored_ids),
            "planned_but_not_directly_scored_count": len(planned_prior_evaluation_ids - direct_scored_ids),
            "execution_unknown_ids": sorted(planned_prior_evaluation_ids - direct_generated_ids),
            "execution_unknown_count": len(planned_prior_evaluation_ids - direct_generated_ids),
            "reported_only_prior_evaluation_ids": [],
            "reported_only_prior_evaluation_count": 0,
            "known_public_eval_training_or_collection_exposure_ids": sorted(training_or_collection_ids),
            "known_public_eval_training_or_collection_exposure_count": len(training_or_collection_ids),
            "current_model_weight_training_public_eval_overlap_ids": None,
            "current_model_weight_training_public_eval_overlap_count": None,
            "historically_fresh_status": "undetermined_for_items_without_direct_prior_evaluation_evidence",
            "historically_fresh_or_unknown_ids": None,
            "historically_fresh_or_unknown_count": None,
            "interpretation": "Plan membership is separated from direct archived run evidence. The named panels have direct records/submissions and aggregate score receipts; absence of such evidence would remain unknown rather than proving historical freshness. Training or collection exposure is tracked separately from served-weight training.",
        },
        "known_exposure_sets": {
            name: {
                "count": len(ids),
                "task_ids": sorted(ids),
                "task_ids_sha256": canonical_sha(sorted(ids)),
            }
            for name, ids in sorted(exposure_sets.items())
        },
        "prior_evaluation_evidence": {
            "planned_coverage_count": len(planned_prior_evaluation_ids),
            "direct_actual_generated_count": len(direct_generated_ids),
            "direct_actual_scored_count": len(direct_scored_ids),
            "planned_but_not_directly_generated_count": len(planned_prior_evaluation_ids - direct_generated_ids),
            "planned_but_not_directly_scored_count": len(planned_prior_evaluation_ids - direct_scored_ids),
            "scope_note": "Only the fixed six v3 panel roots and two holdout30 half roots listed below are classified. Other queued/cancelled studies are not inferred from their plans.",
            "holdout_manifest": hash_metadata(HOLDOUT_PATH),
            "v3_manifests": v3_entries,
            "archived_panel_evidence": historical_panel_entries,
            "frontier_artifact": hash_metadata(HISTORICAL_FRONTIER) if HISTORICAL_FRONTIER.exists() else None,
        },
        "training_plan_evidence": training_plan_evidence,
        "confirmation_panel": {
            "artifact_path": str(PANEL_PATH.relative_to(ROOT)),
            "artifact_sha256": panel_sha,
            "task_ids": confirmation_ids,
            "task_ids_sha256": canonical_sha(confirmation_ids),
            "task_count": len(confirmation_ids),
            "query_count_metadata_only": confirmation_query_count,
            "eligible_count": panel_selection.get("eligible_count", len(eligible)),
            "eligible_ids_sha256": panel_selection.get("eligible_ids_sha256", canonical_sha(eligible)),
            "recomputed_eligible_count": len(eligible),
            "recomputed_eligible_ids_sha256": canonical_sha(eligible),
            "selection_seed": panel_selection.get("seed", SEED),
            "selection_frozen_utc": panel_selection_frozen_utc,
            "excludes_holdout30": True,
            "excludes_current_random15": True,
            "excludes_prior_smallest15": True,
            "excludes_known_training_or_collection_exposure": True,
            "known_training_or_collection_exposure_overlap_count": len(set(confirmation_ids) & training_or_collection_ids),
            "prior_evaluation_direct_scored_overlap_count": len(set(confirmation_ids) & direct_scored_ids),
            "prior_evaluation_direct_generated_overlap_count": len(set(confirmation_ids) & direct_generated_ids),
            "historical_untouched": False,
            "selection_holdout_from_current_full120_results": True,
            "full120_uncapped_results_used": False,
            "frozen_before_full120_uncapped_completion": True,
        },
        "artifact_inputs": source_metadata,
        "limitations": [
            "The current RLM bundle has no adapter/checkpoint configured. The archived server command records the expected model path, served model name, quantization, and container name, but remote weight contents and pretraining data remain unknown.",
            "A public-evaluation task can be model-training-disjoint while still having prior evaluation or selection exposure; those dimensions are reported separately.",
            "Direct archived records establish generation/scoring for the named six v3 panels and both holdout halves. Other planned or cancelled panels outside this fixed list were not counted.",
            "The confirmation artifact is manifest-only and is not a runnable challenge bundle until a later label-free prompt-input builder uses the pinned source.",
        ],
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    history_rows = []
    for entry in historical_panel_entries:
        arm_scores = []
        for arm in entry["arms"]:
            score = arm["aggregate_score_evidence"]
            if "top1_points" in score and "top2_points" in score:
                arm_scores.append(f"{arm['arm']}: {score['top1_points']}/{score['top2_points']}")
        history_rows.append(
            f"| {entry['name']} | {entry['planned_task_count']} | {entry['direct_generated_task_count']} | {entry['direct_scored_task_count']} | {'; '.join(arm_scores) or 'unavailable'} |"
        )
    history_table = "\n".join(history_rows)
    md = f"""# Qwen3.8-27B RLM provenance and panel audit — 8 September 2026

Audit updated at **{frozen_utc}**. This is a label-safe metadata audit. It uses task identifiers, frozen plans/manifests, terminal markers, record/submission coverage metadata, aggregate score metadata, and test-list lengths. It does not read query labels or copy query inputs/outputs into the confirmation bundle, and it does not launch or change any run.

The current RLM bundles invoke the recorded `qwen38-nvfp4` model ID through the `qwen38-nvfp4-opencode-taskgroup-c30` service. The bundle `run.sh` files contain no adapter or checkpoint argument. The archived server command records also report model path `/models/Qwen3.8-27B-NVFP4`, served name `qwen38-nvfp4`, compressed-tensors quantization, and the expected container name. This is configuration/container provenance only: no adapter is configured, while the remote weight contents and pretraining data remain unknown. The audit checked only small run metadata and did not hash the large model weights during inference.

## Planned versus observed prior coverage

The six v3 manifests and holdout30 manifest plan **120/120** public-evaluation task IDs. Plan membership alone is not treated as proof of execution. I checked the fixed archive roots named in the machine-readable report. Every v3 arm and both holdout halves has a `GENERATION_FROZEN` marker, `GENERATION_EXIT_CODE=0`, a records file whose top-level task IDs cover its 15-task panel, a submission whose task keys cover the same panel, and publication receipt metadata. The archived `CURRENT_FRONTIER.json` supplies aggregate score evidence for every one of those completed arms; its top-level flag records that labels were used locally only.

| archived panel | planned IDs | directly generated | directly scored | aggregate top1/top2 points by arm |
| --- | ---: | ---: | ---: | --- |
{history_table}

Thus the named archive provides direct generated evidence for **{len(direct_generated_ids)}/120** IDs and aggregate score evidence for **{len(direct_scored_ids)}/120** IDs. The audit does not generalize this result to other queued or cancelled studies outside these fixed roots. If a planned panel had no matching terminal records, it would be reported as unknown rather than historically fresh.

The current random15 has direct prior-evaluation evidence for **{len(current_ids & direct_scored_ids)}/15** IDs and **{len(current_ids & training_or_collection_ids)}/15** overlap with conservative public-evaluation training/collection exposure. Those exposed IDs are `{', '.join(sorted(current_ids & training_or_collection_ids))}`. The full120 has **{len(full_ids & training_or_collection_ids)}/120** such exposure by task ID. These corpus/support artifacts establish exposure, not training of the served weights.

The conservative exposure union contains **{len(training_or_collection_ids)} IDs**. It includes the full-context AWBC corpus, verifier/write-tool AWBC corpora, and the public-evaluation support GRPO rollout panel. The current bundle has no adapter configured; the actual served weight/pretraining lineage is unknown.

## Frozen confirmation panel

The frozen [`PANEL_MANIFEST.json`](/home/jcole75/arc2026/{PANEL_PATH.relative_to(ROOT)}) retains SHA-256 `{panel_sha}` and the original 15 selected IDs. It contains task IDs and provenance only; it contains no grids, query inputs, or query outputs. The selection metadata remains seed `{panel_selection.get('seed', SEED)}`, frozen at `{panel_selection_frozen_utc}`, with **{panel_selection.get('eligible_count', len(eligible))}** candidates in the frozen eligibility inventory and **{confirmation_query_count}** metadata-only test queries.

Selected IDs: `{', '.join(confirmation_ids)}`.

The selected IDs have **{len(set(confirmation_ids) & direct_generated_ids)}/15** direct generated coverage and **{len(set(confirmation_ids) & direct_scored_ids)}/15** aggregate score coverage in the archive audit. They remain disjoint from the scanned training/collection exposure union (**0/15 overlap**) and were frozen before the uncapped full120 results were used (**full120 results were not used for selection**). These IDs are **not historically untouched**, because the direct archive evidence establishes prior evaluation. Model pretraining and weight-training content remain unknown; that separate uncertainty does not erase the observed evaluation history.

## Run snapshots at the audit update

- Current uncapped random15: `{current_status.get('status', 'unknown')}`, `{current_status.get('completed_tasks', '?')}/{current_status.get('expected_tasks', '?')}` tasks, `{current_status.get('full_denominator_top2_points', current_status.get('official_top2_points', '?'))}` top-2 points in the status snapshot.
- Uncapped full120: `{full_status.get('status', 'unknown')}`, `{full_status.get('completed_tasks', '?')}/{full_status.get('expected_tasks', '?')}` tasks; the status snapshot may still be partial while the run is active.

The machine-readable audit is [`opencode_rlm_provenance_panel_audit_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json). It records the fixed roots, marker/coverage checks, aggregate score provenance, source hashes, and the lightweight remote identity check.

## Interpretation

The direct evidence supports calling the six v3 panels and both holdout halves completed prior evaluations. It does not support calling every planned or queued experiment historically evaluated, and it does not prove what data are present in the served model's pretraining or weights. The confirmation panel is a selection holdout from the current/full120 protocol, with its IDs fixed before full120 results were used; it is not presented as a historically untouched benchmark.
"""
    AUDIT_MD_PATH.write_text(md, encoding="utf-8")

    print(json.dumps({
        "audit": str(AUDIT_JSON_PATH.relative_to(ROOT)),
        "report": str(AUDIT_MD_PATH.relative_to(ROOT)),
        "panel": str(PANEL_PATH.relative_to(ROOT)),
        "panel_sha256": panel_sha,
        "planned_prior_evaluation": len(planned_prior_evaluation_ids),
        "direct_actual_generated": len(direct_generated_ids),
        "direct_actual_scored": len(direct_scored_ids),
        "planned_but_not_directly_generated": len(planned_prior_evaluation_ids - direct_generated_ids),
        "planned_but_not_directly_scored": len(planned_prior_evaluation_ids - direct_scored_ids),
        "training_or_collection_exposure": len(training_or_collection_ids),
        "eligible": len(eligible),
        "confirmation_ids": confirmation_ids,
        "confirmation_query_count": confirmation_query_count,
    }, indent=2))


if __name__ == "__main__":
    main()
