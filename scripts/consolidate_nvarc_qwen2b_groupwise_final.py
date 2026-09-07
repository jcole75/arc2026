#!/usr/bin/env python3
"""Consolidate the corrected mdlARC/NVARC groupwise task-ID experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def source(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    require(resolved.is_file(), f"source missing: {resolved}")
    return {"path": str(resolved), "sha256": sha256(resolved)}


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mdl-verification", type=Path, required=True)
    parser.add_argument("--long-verification", type=Path, required=True)
    parser.add_argument("--horizon-selection", type=Path, required=True)
    parser.add_argument("--frontier-verification", type=Path, required=True)
    parser.add_argument("--native-full-support-verification", type=Path, required=True)
    parser.add_argument("--private-staging", type=Path, required=True)
    parser.add_argument("--local-evidence", type=Path, required=True)
    parser.add_argument("--checkpoint-verification", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "mdl": args.mdl_verification,
        "long": args.long_verification,
        "horizon_selection": args.horizon_selection,
        "frontier": args.frontier_verification,
        "native_full_support": args.native_full_support_verification,
        "private_staging": args.private_staging,
        "local_evidence": args.local_evidence,
    }
    receipts = {name: source(path) for name, path in paths.items()}
    values = {name: load(Path(receipt["path"])) for name, receipt in receipts.items()}
    mdl, long_run, selection, frontier, native, private, local_evidence = (
        values[name]
        for name in ("mdl", "long", "horizon_selection", "frontier", "native_full_support", "private_staging", "local_evidence")
    )
    require(mdl.get("status") == "verified_complete", "mdlARC result is not verified complete")
    require(long_run.get("status") in {"verified", "verified_complete"}, "long continuation is not verified")
    require(selection.get("status") == "verified", "independent horizon selection is not verified")
    selector = Path(__file__).resolve().parent / "select_nvarc_qwen2b_independent_groupwise_horizons.py"
    require(
        selector.is_file()
        and selection.get("source_hashes", {}).get("selector_sha256") == sha256(selector),
        "independent horizon selector implementation drift",
    )
    require(selection.get("no_id", {}).get("endpoint_bracketed") is True, "no-ID horizon remains unbracketed")
    require(selection.get("fresh_id", {}).get("endpoint_bracketed") is True, "fresh-ID horizon remains unbracketed")
    require(frontier.get("status") == "verified", "support-stratified frontier is not verified")
    require(frontier.get("selected_arm") in frontier.get("scores", {}), "frontier selected arm is missing")
    transferred = frontier.get("independent_horizons", {})
    require(set(transferred) == {"no_id", "fresh_id"}, "frontier horizon receipt drift")
    require(
        int(transferred["no_id"]["steps"]) == int(selection["no_id"]["steps"])
        and float(transferred["no_id"]["lora_learning_rate_group30"])
        == float(selection["no_id"]["lora_learning_rate"])
        and int(transferred["fresh_id"]["steps"]) == int(selection["fresh_id"]["steps"])
        and int(transferred["fresh_id"]["prompt_steps"])
        == int(selection["fresh_id"]["prompt_steps"])
        and float(transferred["fresh_id"]["lora_learning_rate_group30"])
        == float(selection["fresh_id"]["lora_learning_rate"])
        and float(transferred["fresh_id"]["prompt_learning_rate_group30"])
        == float(selection["fresh_id"]["prompt_learning_rate"]),
        "frontier horizon transfer drift",
    )
    require(native.get("status") == "verified", "native full-support reference is not verified")
    require(native.get("schema") == "nvarc-native-full-support-full30-independent-verification-v1", "native reference schema drift")
    require(int(native["independent_score"]["task_count"]) == 30, "native reference is not full30")
    require(private.get("verification", {}).get("private_replay_staged_label_free") is True, "private replay is not staged label-free")
    script_root = Path(__file__).resolve().parent
    for filename in ("run_nvarc_qwen2b_groupwise_private_prediction.sh", "verify_nvarc_qwen2b_groupwise_private_prediction.py"):
        path = script_root / filename
        require(path.is_file() and private["files"].get(filename) == sha256(path), f"private replay implementation drift: {filename}")
    require(
        local_evidence.get("status") == "verified_complete"
        and local_evidence.get("schema")
        == "nvarc-qwen2b-local-taskid-evidence-bundle-v1",
        "local task-ID evidence bundle is not verified",
    )
    sealer = script_root / "seal_nvarc_qwen2b_local_taskid_evidence.py"
    require(
        sealer.is_file() and local_evidence.get("sealer_sha256") == sha256(sealer),
        "local evidence sealer hash drift",
    )
    expected_local_sources = {
        "id_stop_verification",
        "id_stop_selection",
        "shared_airv128_verification",
        "groupwise_full30_verification",
        "groupwise_replication_verification",
    }
    require(
        set(local_evidence.get("sources", {})) == expected_local_sources,
        "local evidence source coverage drift",
    )
    require(
        all(
            local_evidence.get("label_safety", {}).get(key) is True
            for key in (
                "all_source_receipts_verified_before_sealing",
                "source_solution_hashes_preserved",
                "no_predictions_or_scores_recomputed",
            )
        ),
        "local evidence label-safety receipt drift",
    )
    require(
        all(
            key in local_evidence
            for key in (
                "task_local_airv4_selected",
                "task_local_airv128_selected",
                "groupwise_full30_airv128",
                "groupwise_disjoint10_airv128_best_shared",
            )
        ),
        "local comparison coverage drift",
    )
    for name, receipt in local_evidence.get("sources", {}).items():
        path = Path(receipt["path"])
        require(
            path.is_file() and sha256(path) == receipt["sha256"],
            f"local evidence source drift: {name}",
        )

    frontier_path = Path(receipts["frontier"]["path"])
    frontier_root = frontier_path.parent.parent
    analysis_path = frontier_root / "analysis.json"
    require(analysis_path.is_file() and frontier.get("analysis_sha256") == sha256(analysis_path), "frontier analysis hash drift")
    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("selected_arm") == frontier["selected_arm"], "frontier analysis selection drift")
    analysis_rows = {row["arm"]: row for row in analysis.get("records", [])}
    require(set(analysis_rows) == set(frontier["scores"]), "frontier analysis arm coverage drift")
    selected_arm = frontier["selected_arm"]
    selected_score = frontier["scores"][selected_arm]
    selected_row = analysis_rows[selected_arm]
    native_score = native["independent_score"]
    selected_tasks = set(selected_score["exact_tasks"])
    native_tasks = set(native_score["exact_tasks"])
    selected_seconds = float(selected_row["ttt_seconds"]) + float(selected_row["decode_seconds"])
    native_seconds = float(native["native_seconds_per_task"]) * int(native_score["task_count"])
    comparison = {
        "selected_arm": selected_arm,
        "groupwise_exact": int(selected_score["exact_task_count"]),
        "groupwise_macro_cell": float(selected_score["macro_best_attempt_cell_accuracy"]),
        "groupwise_ttt_seconds": float(selected_row["ttt_seconds"]),
        "groupwise_decode_seconds": float(selected_row["decode_seconds"]),
        "groupwise_total_seconds": selected_seconds,
        "native_exact": int(native_score["exact_task_count"]),
        "native_macro_cell": float(native_score["macro_best_attempt_cell_accuracy"]),
        "native_total_seconds": native_seconds,
        "end_to_end_speedup_vs_native": native_seconds / selected_seconds,
        "groupwise_only_exact_tasks": sorted(selected_tasks - native_tasks),
        "native_only_exact_tasks": sorted(native_tasks - selected_tasks),
    }
    comparison["beats_full_support_on_any_declared_axis"] = (
        comparison["groupwise_exact"] > comparison["native_exact"]
        or comparison["groupwise_total_seconds"] < comparison["native_total_seconds"]
        or bool(comparison["groupwise_only_exact_tasks"])
    )
    frontier_records = []
    for arm in sorted(analysis_rows):
        row, arm_score = analysis_rows[arm], frontier["scores"][arm]
        frontier_records.append(
            {
                "arm": arm,
                "exact_task_count": int(arm_score["exact_task_count"]),
                "task_count": int(arm_score["task_count"]),
                "macro_best_attempt_cell_accuracy": float(
                    arm_score["macro_best_attempt_cell_accuracy"]
                ),
                "exact_tasks": arm_score["exact_tasks"],
                "ttt_seconds": float(row["ttt_seconds"]),
                "decode_seconds": float(row["decode_seconds"]),
                "total_seconds": float(row["ttt_seconds"])
                + float(row["decode_seconds"]),
            }
        )

    checkpoint_receipts = []
    for index, path in enumerate(args.checkpoint_verification):
        item = source(path)
        value = load(Path(item["path"]))
        require(value.get("status") == "verified", f"checkpoint gate {index} is not verified")
        require(value.get("schema") in {"nvarc-qwen2b-checkpoint1000-freshid-dev10-verification-v1", "nvarc-qwen2b-checkpoint-freshid-dev10-verification-v1"}, f"checkpoint gate {index} schema drift")
        checkpoint_receipts.append({**item, "checkpoint_step": int(value.get("checkpoint_step", 1000)), "selected_arm": value["selected_arm"], "scores": value["scores"]})
    checkpoint_receipts.sort(key=lambda row: row["checkpoint_step"])

    consolidated = {
        "schema": "mdlarc-nvarc-qwen2b-groupwise-final-consolidation-v1",
        "status": "verified_complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {**receipts, "frontier_analysis": source(analysis_path)},
        "checkpoint_development_gates": checkpoint_receipts,
        "mdl": {
            "baseline_airv128": mdl["baseline_airv128"]["independent_score"],
            "ttt1000_airv128": mdl["ttt1000_airv128"]["independent_score"],
        },
        "verified_local_taskid_comparisons": {
            key: local_evidence[key]
            for key in (
                "task_local_airv4_selected",
                "task_local_airv128_selected",
                "groupwise_full30_airv128",
                "groupwise_disjoint10_airv128_best_shared",
            )
        },
        "independent_horizons": {"no_id": selection["no_id"], "fresh_id": selection["fresh_id"]},
        "long_continuation_verification": long_run,
        "frontier_scores": frontier["scores"],
        "frontier_records": frontier_records,
        "full_support_comparison": comparison,
        "private_replay": {
            "status": "staged_label_free",
            "runner_sha256": private["files"]["run_nvarc_qwen2b_groupwise_private_prediction.sh"],
            "verifier_sha256": private["files"]["verify_nvarc_qwen2b_groupwise_private_prediction.py"],
            "actual_private_score_claimed": False,
        },
    }
    output = args.output_root.resolve()
    atomic_json(output / "consolidated_results.json", consolidated)
    local_table_lines: list[str] = []
    local_sections = (
        ("Task-local AIRV4 selected controls", "task_local_airv4_selected"),
        ("Task-local AIRV128 selected controls", "task_local_airv128_selected"),
        ("Groupwise full30 AIRV128 controls", "groupwise_full30_airv128"),
    )
    for title, key_name in local_sections:
        local_table_lines.extend(
            [
                f"### {title}",
                "",
                "| Condition | Exact | Macro cell | TTT seconds | Decode seconds | Total seconds |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for condition, row in sorted(local_evidence[key_name].items()):
            ttt = float(row["ttt_seconds"])
            decode = float(row["decode_seconds"])
            local_table_lines.append(
                f"| `{condition}` | {row['exact_task_count']}/{row['task_count']} | "
                f"{100 * float(row['macro_best_attempt_cell_accuracy']):.2f}% | "
                f"{ttt:.2f} | {decode:.2f} | {ttt + decode:.2f} |"
            )
        local_table_lines.append("")
    replication = local_evidence["groupwise_disjoint10_airv128_best_shared"]
    replication_ttt = float(replication["ttt_seconds"])
    replication_decode = float(replication["decode_seconds"])
    local_table_lines.extend(
        [
            "### Disjoint10 AIRV128 shared-ID replication",
            "",
            "| Condition | Exact | Macro cell | TTT seconds | Decode seconds | Total seconds |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| `shared_id` | {replication['exact_task_count']}/{replication['task_count']} | "
            f"{100 * float(replication['macro_best_attempt_cell_accuracy']):.2f}% | "
            f"{replication_ttt:.2f} | {replication_decode:.2f} | "
            f"{replication_ttt + replication_decode:.2f} |",
            "",
        ]
    )
    horizon_table_lines = [
        "## Independently selected grouped-TTT horizons",
        "",
        "| Condition | Updates | Exact | Macro cell | Decode validity | TTT seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in ("no_id", "fresh_id"):
        for row in selection[condition]["records"]:
            valid = row.get("valid_decode_views")
            requested = row.get("requested_decode_views")
            validity = (
                f"{int(valid)}/{int(requested)}"
                if valid is not None and requested is not None
                else "not recorded"
            )
            cell = 100 * float(row["score"]["macro_best_attempt_cell_accuracy"])
            cell_text = f"fallback {cell:.2f}%" if valid == 0 and requested else f"{cell:.2f}%"
            horizon_table_lines.append(
                f"| `{condition}:{row['arm']}` | {row['steps']} | "
                f"{row['score']['exact_task_count']}/{len(selection['task_ids'])} | "
                f"{cell_text} | {validity} | {float(row['ttt_seconds']):.2f} |"
            )
    horizon_table_lines.extend(
        [
            "",
            "A macro-cell value marked `fallback` comes from deterministic query-input "
            "attempts after every requested AIRV view failed to parse; it is not decoded "
            "model quality.",
            "",
        ]
    )
    lines = [
        "# Final mdlARC and NVARC Qwen 2B task-ID results",
        "",
        "All values below come from independently verified receipts. The private path is staged and label-free; no private score is claimed.",
        "",
        "## Final groupwise comparison",
        "",
        "| Method | Exact | Macro cell | Total seconds |",
        "| --- | ---: | ---: | ---: |",
        *[
            f"| `{row['arm']}` | {row['exact_task_count']}/{row['task_count']} | {100 * row['macro_best_attempt_cell_accuracy']:.2f}% | {row['total_seconds']:.2f} |"
            for row in frontier_records
        ],
        f"| **Native full support** | {comparison['native_exact']}/30 | {100 * comparison['native_macro_cell']:.2f}% | {native_seconds:.2f} |",
        "",
        f"Selected groupwise arm: **`{selected_arm}`**.",
        f"End-to-end speedup: **{comparison['end_to_end_speedup_vs_native']:.2f}x**.",
        f"Groupwise-only exact tasks: {', '.join(comparison['groupwise_only_exact_tasks']) or 'none'}.",
        f"Native-only exact tasks: {', '.join(comparison['native_only_exact_tasks']) or 'none'}.",
        "",
        *horizon_table_lines,
        "## Verified local task-ID controls",
        "",
        "The sealed local bundle preserves the independently verified no-ID, shared-ID, and factorized-ID task-local and groupwise controls with their original source hashes.",
        "",
        *local_table_lines,
        "## Private replay",
        "",
        "The selected recipe can be replayed on input-only private challenges with fresh zero task/task-view IDs. It emits predictions and verification hashes but no score.",
    ]
    atomic_text(output / "consolidated_report.md", "\n".join(lines) + "\n")
    (output / "CONSOLIDATION_COMPLETE").touch()
    print(json.dumps(consolidated, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
