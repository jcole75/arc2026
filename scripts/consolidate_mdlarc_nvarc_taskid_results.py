#!/usr/bin/env python3
"""Consolidate only independently verified mdlARC/NVARC task-ID artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10 import (
    competitive as fresh_competitive,
)
from verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10 import (
    select_no_id as select_fresh_no_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "mdl_verification",
        "fixed_verification",
        "update_verification",
        "id_stop_verification",
        "id_stop_selection",
        "shared_id_frontier_verification",
        "shared_id_airv128_verification",
        "groupwise_initial_verification",
        "groupwise_single_verification",
        "group2_lora_verification",
        "group5_lora_verification",
        "group10_lora_verification",
        "groupwise_confirmation_verification",
        "horizon_verification",
        "horizon_confirmation_verification",
        "groupwise_shared_airv128_verification",
        "fresh_selection_decision",
        "decode_verification",
        "zero_support_verification",
        "visible_overlap_audit",
        "arc2_overlap_audit",
        "base_provenance_audit",
        "checkpoint_summary",
        "checkpoint_ttt1000_verification",
        "checkpoint_ttt1000_epoch500_verification",
        "checkpoint_ttt1000_epoch500_first10_verification",
        "task_rng_probe",
        "high_fidelity_progression",
        "midpoint_progression",
        "task_embedding_lr1e4_verification",
        "task_embedding_lr1e3_verification",
        "memory_analysis",
        "lr_analysis",
        "short_verification",
        "long_verification",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--fresh-verification", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def require_status(name: str, value: dict[str, Any], allowed: set[str]) -> None:
    if value.get("status") not in allowed:
        raise ValueError(f"{name} is not independently verified: {value.get('status')!r}")


def score_text(score: dict[str, Any]) -> str:
    if "task_hits" in score:
        return f"{int(score['task_hits'])}/{int(score['total_tasks'])}"
    return f"{float(score['score']):g}/{int(score['max_score'])}"


def task_ids_text(value: dict[str, Any]) -> str:
    task_ids = [str(task_id) for task_id in value.get("exact_tasks", [])]
    return ", ".join(task_ids) if task_ids else "—"


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    names = (
        "mdl_verification",
        "fixed_verification",
        "update_verification",
        "id_stop_verification",
        "id_stop_selection",
        "shared_id_frontier_verification",
        "shared_id_airv128_verification",
        "groupwise_initial_verification",
        "groupwise_single_verification",
        "group2_lora_verification",
        "group5_lora_verification",
        "group10_lora_verification",
        "groupwise_confirmation_verification",
        "horizon_verification",
        "horizon_confirmation_verification",
        "groupwise_shared_airv128_verification",
        "fresh_selection_decision",
        "decode_verification",
        "zero_support_verification",
        "visible_overlap_audit",
        "arc2_overlap_audit",
        "base_provenance_audit",
        "checkpoint_summary",
        "checkpoint_ttt1000_verification",
        "checkpoint_ttt1000_epoch500_verification",
        "checkpoint_ttt1000_epoch500_first10_verification",
        "task_rng_probe",
        "high_fidelity_progression",
        "midpoint_progression",
        "task_embedding_lr1e4_verification",
        "task_embedding_lr1e3_verification",
        "memory_analysis",
        "lr_analysis",
        "short_verification",
        "long_verification",
    )
    sources = {name: getattr(args, name).resolve() for name in names}
    if args.fresh_verification is not None:
        sources["fresh_verification"] = args.fresh_verification.resolve()
    for name, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    values = {name: load(path) for name, path in sources.items()}
    script_root = Path(__file__).resolve().parent
    implementation_sources = {
        "consolidator": Path(__file__).resolve(),
        "consolidation_runner": script_root / "run_consolidate_mdlarc_nvarc_taskid_results.sh",
        "private_prediction_runner": script_root / "run_nvarc_qwen2b_private_prediction.sh",
        "selected_private_prediction_runner": script_root / "run_selected_nvarc_qwen2b_private_prediction.sh",
        "private_prediction_verifier": script_root / "verify_nvarc_qwen2b_private_prediction.py",
        "long_result_verifier": script_root / "verify_nvarc_qwen2b_taskid_long_continue.py",
        "shared_id_frontier_verifier": (
            script_root / "verify_nvarc_qwen2b_shared_id_lr_stop_frontier.py"
        ),
        "shared_id_airv128_verifier": (
            script_root / "verify_nvarc_qwen2b_shared_id_lr_stop_airv128.py"
        ),
        "fresh_groupwise_runner": (
            script_root / "run_local_nvarc_qwen2b_groupwise_shared_airv128_fresh10.sh"
        ),
        "fresh_groupwise_analyzer": (
            script_root / "analyze_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py"
        ),
        "fresh_groupwise_verifier": (
            script_root / "verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py"
        ),
        "lr_probe_analyzer": script_root / "analyze_nvarc_qwen2b_lr_probes.py",
    }
    for name, path in implementation_sources.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    for name in (
        "mdl_verification",
        "fixed_verification",
        "update_verification",
        "id_stop_verification",
        "shared_id_frontier_verification",
        "shared_id_airv128_verification",
        "groupwise_initial_verification",
        "groupwise_single_verification",
        "group2_lora_verification",
        "group5_lora_verification",
        "group10_lora_verification",
        "groupwise_confirmation_verification",
        "horizon_verification",
        "horizon_confirmation_verification",
        "groupwise_shared_airv128_verification",
        "decode_verification",
        "zero_support_verification",
        "checkpoint_summary",
        "checkpoint_ttt1000_verification",
        "checkpoint_ttt1000_epoch500_verification",
        "checkpoint_ttt1000_epoch500_first10_verification",
        "task_rng_probe",
        "high_fidelity_progression",
        "midpoint_progression",
        "task_embedding_lr1e4_verification",
        "task_embedding_lr1e3_verification",
        "short_verification",
    ):
        require_status(name, values[name], {"verified_complete"})
    require_status("long_verification", values["long_verification"], {"verified", "verified_complete"})
    require_status("id_stop_selection", values["id_stop_selection"], {"complete"})
    require_status(
        "fresh_selection_decision",
        values["fresh_selection_decision"],
        {"selected", "not_selected"},
    )
    require_status("memory_analysis", values["memory_analysis"], {"complete"})
    require_status("lr_analysis", values["lr_analysis"], {"complete"})
    if values["lr_analysis"].get("analyzer_sha256") != digest(
        implementation_sources["lr_probe_analyzer"]
    ):
        raise ValueError("LR analysis implementation hash drift")
    require_status("visible_overlap_audit", values["visible_overlap_audit"], {"PASS"})
    require_status("arc2_overlap_audit", values["arc2_overlap_audit"], {"PASS"})
    require_status(
        "base_provenance_audit",
        values["base_provenance_audit"],
        {"verified_with_exposure_caveat"},
    )

    receipt = {
        name: {"path": str(path), "sha256": digest(path)}
        for name, path in sources.items()
    }
    bundle = {
        "status": "verified_complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_receipts": receipt,
        "implementation_receipts": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in implementation_sources.items()
        },
        "results": values,
    }
    output = args.output_root.resolve()
    atomic_json(output / "consolidated_results.json", bundle)

    mdl = values["mdl_verification"]
    mdl_training = mdl["training"]
    baseline = mdl["baseline_airv128"]["independent_score"]
    mdl_ttt = mdl["ttt1000_airv128"]["independent_score"]
    checkpoint_ttt = values["checkpoint_ttt1000_verification"]
    checkpoint_ttt_e500 = values["checkpoint_ttt1000_epoch500_verification"]
    checkpoint_ttt_e500_first10 = values[
        "checkpoint_ttt1000_epoch500_first10_verification"
    ]
    checkpoint_curve = values["checkpoint_summary"].get("epochs", [])
    if [int(row["epoch"]) for row in checkpoint_curve] != [50, 100, 200, 300, 400, 500, 600, 650]:
        raise ValueError("lightweight checkpoint epoch coverage drift")
    checkpoint_ttt_score = checkpoint_ttt["evaluation"]["independent_score"]
    checkpoint_ttt_e500_score = checkpoint_ttt_e500["evaluation"]["independent_score"]
    if (
        int(checkpoint_ttt_e500_first10.get("epoch", -1)) != 500
        or checkpoint_ttt_e500_first10.get("panel") != "first10"
        or int(checkpoint_ttt_e500_first10.get("ttt_steps", -1)) != 1000
        or checkpoint_ttt_e500_first10.get("task_rng_verified") is not True
    ):
        raise ValueError("epoch-500 first10 TTT receipt drift")
    checkpoint_replay = checkpoint_ttt["first10_replay_comparison"]
    task_rng_probe = values["task_rng_probe"]
    high_fidelity = values["high_fidelity_progression"]
    if [int(row["epoch"]) for row in high_fidelity.get("epochs", [])] != [500, 600, 650]:
        raise ValueError("high-fidelity checkpoint epoch coverage drift")
    midpoint = values["midpoint_progression"]
    if int(midpoint.get("epoch", -1)) != 550:
        raise ValueError("midpoint checkpoint epoch drift")
    task_embedding_lr1e4 = values["task_embedding_lr1e4_verification"]
    task_embedding_lr1e3 = values["task_embedding_lr1e3_verification"]
    for expected_lr, control in (
        (1e-4, task_embedding_lr1e4),
        (1e-3, task_embedding_lr1e3),
    ):
        expected_fields = {
            "ttt_train_scope": "task_embedding",
            "ttt_steps_per_task": 1000,
            "ttt_adamw_lr": expected_lr,
            "airv_views": 128,
            "trainable_parameter_names": ["example_embedding.weight"],
            "task_rng_verified": True,
        }
        for key, expected in expected_fields.items():
            if control.get(key) != expected:
                raise ValueError(
                    f"task-embedding control {expected_lr:g} {key} drift: "
                    f"{control.get(key)!r}"
                )
    task_embedding_lr1e4_score = task_embedding_lr1e4["independent_score"]
    task_embedding_lr1e3_score = task_embedding_lr1e3["independent_score"]
    decode = values["decode_verification"]
    zero_support = values["zero_support_verification"]
    zero_support_rows = zero_support.get("records", [])
    if {row.get("arm") for row in zero_support_rows} != {
        "zero_support_airv4",
        "zero_support_airv128",
    }:
        raise ValueError("zero-support arm coverage drift")
    if zero_support.get("support_safety") != (
        "zero support examples consumed and zero optimizer updates for every task"
    ):
        raise ValueError("zero-support safety receipt drift")
    if not all(row.get("score_identical_to_copy") is True for row in zero_support_rows):
        raise ValueError("zero-support score differs from input-copy baseline")
    visible_overlap = values["visible_overlap_audit"]
    visible_summary = visible_overlap.get("summary", {})
    visible_corpus = visible_overlap.get("corpus", {})
    if (
        visible_summary.get("tasks") != 30
        or visible_summary.get("tasks_with_exact_pair_overlap") != []
        or visible_summary.get("tasks_with_d4_color_canonical_pair_overlap") != []
        or visible_corpus.get("rows") != 3_989_387
        or len(visible_corpus.get("files", [])) != 32
    ):
        raise ValueError("full-corpus Hard100 visible-overlap audit drift")
    arc2_overlap = values["arc2_overlap_audit"]
    arc2_summary = arc2_overlap.get("summary", {})
    arc2_corpus = arc2_overlap.get("corpus", {})
    if (
        arc2_summary.get("tasks") != 30
        or arc2_summary.get("training_pairs") != 94
        or arc2_summary.get("tasks_with_exact_pair_overlap") != []
        or arc2_summary.get("tasks_with_d4_color_canonical_pair_overlap") != []
        or arc2_corpus.get("rows") != 3_989_387
        or len(arc2_corpus.get("files", [])) != 32
    ):
        raise ValueError("full-corpus ARC-2 holdout30 visible-overlap audit drift")
    base_provenance = values["base_provenance_audit"]
    exposure = base_provenance.get("validation_exposure", {})
    if (
        base_provenance.get("checkpoint_step") != 17800
        or exposure.get("arc2_evaluation6_unique_task_ids") != 120
        or exposure.get("bundled_holdout30_ids_present_in_validation") != 30
        or exposure.get("missing_holdout_ids") != []
    ):
        raise ValueError("step-17800 base provenance audit drift")
    memory = values["memory_analysis"]
    lr_analysis = values["lr_analysis"]
    lr = lr_analysis["selection"]
    selected_lr_record = next(
        (
            row
            for row in lr_analysis["records"]
            if row["mode"] == "factorized"
            and float(row["model_learning_rate"]) == float(lr["model_learning_rate"])
            and float(row["task_learning_rate"]) == float(lr["best_id_learning_rate"])
        ),
        None,
    )
    selected_paired_loss = (
        selected_lr_record.get("paired_no_id_loss_delta")
        if selected_lr_record is not None
        else None
    )
    if (
        selected_paired_loss is None
        or int(selected_paired_loss.get("paired_steps", -1)) != 100
    ):
        raise ValueError("selected LR arm lacks its paired no-ID loss trace")
    id_selection = values["id_stop_selection"]
    best_factorized_id = id_selection["best_factorized_id"]
    shared_frontier = values["shared_id_frontier_verification"]
    shared_records = shared_frontier.get("records", [])
    best_shared_id = shared_frontier.get("best_shared_id", {})
    shared_controls = shared_frontier.get("controls", {})
    if (
        best_factorized_id.get("mode") != "factorized"
        or shared_frontier.get("schema")
        != "nvarc-qwen2b-shared-id-lr-stop-frontier-verification-v1"
        or len([row for row in shared_records if row.get("mode") == "shared"]) != 20
        or best_shared_id.get("mode") != "shared"
        or set(shared_controls) != {"none", "factorized"}
        or "all 22 predictions completed without a solutions path"
        not in shared_frontier.get("label_safety", "")
    ):
        raise ValueError("selected local ID-arm coverage or identity drift")
    shared_airv128 = values["shared_id_airv128_verification"]
    shared_airv128_records = shared_airv128.get("records", [])
    best_shared_airv128 = shared_airv128.get("best_shared_id", {})
    shared_airv128_controls = shared_airv128.get("controls", {})
    expected_shared_grid = {
        (learning_rate, steps)
        for learning_rate in (1e-4, 3e-4, 1e-3, 3e-3)
        for steps in (4, 8, 16, 32, 64)
    }
    actual_shared_airv128_grid = {
        (float(row["prompt_learning_rate"]), int(row["prompt_steps"]))
        for row in shared_airv128_records
        if row.get("mode") == "shared"
    }
    if (
        shared_airv128.get("schema")
        != "nvarc-qwen2b-shared-id-lr-stop-airv128-verification-v1"
        or shared_airv128.get("task_ids") != shared_frontier.get("task_ids")
        or shared_airv128.get("views") != 128
        or shared_airv128.get("training_view_count") != 4
        or shared_airv128.get("decode_view_count") != 128
        or shared_airv128.get("decode_batch_size") != 64
        or shared_airv128.get("training_stream_receipts_verified") is not True
        or shared_airv128.get("loss_drift_sanity_tolerance")
        != {"relative": 0.15, "absolute": 0.03}
        or not shared_airv128.get("protocol_amendment_sha256")
        or shared_airv128.get("screening_verification_sha256")
        != digest(sources["shared_id_frontier_verification"])
        or len(shared_airv128_records) != 22
        or actual_shared_airv128_grid != expected_shared_grid
        or best_shared_airv128.get("mode") != "shared"
        or set(shared_airv128_controls) != {"none", "factorized"}
        or "all 22 AIRV128 predictions completed without a solutions path"
        not in shared_airv128.get("label_safety", "")
        or "labels were opened only by the analyzer and verifier"
        not in shared_airv128.get("label_safety", "")
    ):
        raise ValueError("AIRV128 shared-ID confirmation coverage or safety drift")
    local_airv128_solve_sets = {
        "no_id": set(shared_airv128_controls["none"].get("exact_tasks", [])),
        "shared": set(best_shared_airv128.get("exact_tasks", [])),
        "factorized": set(
            shared_airv128_controls["factorized"].get("exact_tasks", [])
        ),
    }
    long_rows = values["long_verification"]["eval_records"]
    matched_training = values["long_verification"]["matched_training"]
    matched_compute = values["long_verification"]["matched_cumulative_compute"]
    training_compute = values["long_verification"]["training_compute_by_arm"]
    short_reuse = values["short_verification"]["augmentation_instance_reuse"]
    long_reuse = values["long_verification"]["augmentation_instance_reuse"]
    long_by_arm = {row["arm"]: row for row in long_rows}
    required_long_arms = {
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
        "original_no_id_b1",
        "continued_no_id_b1",
        "continued_factorized_model_no_id_b1",
        "continued_factorized_direct_ids_b1",
        "continued_factorized_b1_fresh_ids",
        "continued_no_id_b16_dev_selected",
        "continued_factorized_b16_dev_selected_fresh_ids",
    }
    if set(long_by_arm) != required_long_arms:
        raise ValueError(f"consolidated long-arm coverage drift: {set(long_by_arm) ^ required_long_arms}")
    for row in long_rows:
        task_count = int(row["total_tasks"])
        batch_size = int(row["train_batch_size"])
        zero_support = str(row["arm"]).endswith("zero_support")
        expected_examples = 0 if zero_support else 64 * task_count
        expected_updates = 0 if zero_support else ((64 + batch_size - 1) // batch_size) * task_count
        if (
            int(row.get("support_examples_consumed", -1)) != expected_examples
            or int(row.get("optimizer_steps", -1)) != expected_updates
        ):
            raise ValueError(f"long-arm TTT batch accounting drift: {row['arm']}")
    private_selection = values["long_verification"].get("private_selection", {})
    private_candidates = [
        row for row in long_rows if not str(row["arm"]).endswith("zero_support")
    ]
    expected_private = min(
        private_candidates,
        key=lambda row: (
            -int(row["task_hits"]),
            -float(row["macro_best_attempt_cell_accuracy"]),
            float(row["ttt_seconds"]),
            float(row["decode_seconds"]),
            str(row["arm"]),
        ),
    )
    if (
        private_selection.get("development_selected_arm") != expected_private["arm"]
        or private_selection.get("selection_uses_private_labels") is not False
        or private_selection.get("recipe", {}).get("model_manifest_sha256") is None
    ):
        raise ValueError("private prediction recipe selection drift")
    private_recipe = private_selection["recipe"]
    private_implementation = private_selection.get("implementation", {})
    if (
        private_implementation.get("selection_runner_sha256")
        != digest(implementation_sources["selected_private_prediction_runner"])
        or private_implementation.get("runner_sha256")
        != digest(implementation_sources["private_prediction_runner"])
        or private_implementation.get("verifier_sha256")
        != digest(implementation_sources["private_prediction_verifier"])
        or private_implementation.get("shared_contract_verifier_sha256")
        != digest(implementation_sources["long_result_verifier"])
    ):
        raise ValueError("private prediction implementation hash drift")
    short_rows = values["short_verification"]["eval_records"]
    fixed_rows = values["fixed_verification"]["records"]
    update_rows = values["update_verification"]["records"]
    groupwise_schemas = {
        "groupwise_initial_verification": "nvarc-qwen2b-groupwise-frontier-verification-v1",
        "groupwise_single_verification": "nvarc-qwen2b-groupwise-single-example-verification-v1",
        "group2_lora_verification": "nvarc-qwen2b-group2-lora-lr-verification-v1",
        "group5_lora_verification": "nvarc-qwen2b-group5-lora-lr-verification-v1",
        "group10_lora_verification": "nvarc-qwen2b-group10-lora-lr-verification-v1",
        "groupwise_confirmation_verification": "nvarc-qwen2b-groupwise-confirmation10-verification-v1",
        "horizon_verification": "nvarc-qwen2b-group10-total-horizon-verification-v1",
        "horizon_confirmation_verification": "nvarc-qwen2b-group10-horizon-confirmation-verification-v1",
        "groupwise_shared_airv128_verification": (
            "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1"
        ),
    }
    for name, schema in groupwise_schemas.items():
        if values[name].get("schema") != schema or not values[name].get("records"):
            raise ValueError(f"{name} schema or record coverage drift")
    group_confirmation = values["groupwise_confirmation_verification"]
    if group_confirmation.get("development_panel_disjoint") is not True:
        raise ValueError("groupwise confirmation panel is not disjoint")
    horizon = values["horizon_verification"]
    horizon_by_arm = {row["arm"]: row for row in horizon["records"]}
    horizon_best = horizon.get("family_best", {})
    if (
        len(horizon_by_arm) != 16
        or set(horizon_best) != {"no_id", "factorized"}
        or any(arm not in horizon_by_arm for arm in horizon_best.values())
    ):
        raise ValueError("arm-specific horizon selection coverage drift")
    horizon_confirmation = values["horizon_confirmation_verification"]
    if (
        horizon_confirmation.get("prior_panels_disjoint") is not True
        or horizon_confirmation.get("selection_source_sha256")
        != digest(sources["horizon_verification"])
        or {row["arm"] for row in horizon_confirmation["records"]}
        != {"selected_no_id", "selected_factorized"}
    ):
        raise ValueError("arm-specific horizon confirmation receipt drift")
    horizon_no_id = horizon_by_arm[horizon_best["no_id"]]
    horizon_factorized = horizon_by_arm[horizon_best["factorized"]]
    horizon_no_id_tasks = set(horizon_no_id["score"].get("exact_tasks", []))
    horizon_factorized_tasks = set(
        horizon_factorized["score"].get("exact_tasks", [])
    )
    horizon_confirmation_by_arm = {
        row["arm"]: row for row in horizon_confirmation["records"]
    }
    confirmation_no_id = horizon_confirmation_by_arm["selected_no_id"]
    confirmation_factorized = horizon_confirmation_by_arm["selected_factorized"]
    confirmation_task_differences = []
    no_id_per_task = confirmation_no_id["score"].get("per_task", {})
    factorized_per_task = confirmation_factorized["score"].get("per_task", {})
    for task_id in sorted(set(no_id_per_task) | set(factorized_per_task)):
        no_id_best = [
            float(query["best"])
            for query in no_id_per_task.get(task_id, {}).get("queries", [])
        ]
        factorized_best = [
            float(query["best"])
            for query in factorized_per_task.get(task_id, {}).get("queries", [])
        ]
        if no_id_best != factorized_best:
            confirmation_task_differences.append(task_id)

    shared_replication = values["groupwise_shared_airv128_verification"]
    shared_replication_records = shared_replication["records"]
    shared_replication_by_arm = {
        row["arm"]: row for row in shared_replication_records
    }
    replication_task_ids = [
        "task_1", "task_2", "task_6", "task_9", "task_10",
        "task_11", "task_12", "task_13", "task_14", "task_16",
    ]
    if (
        len(shared_replication_records) != 8
        or len(shared_replication_by_arm) != 8
        or shared_replication.get("task_ids") != replication_task_ids
        or shared_replication.get("development_panel_disjoint") is not True
        or shared_replication.get("decode_view_count") != 128
        or shared_replication.get("decode_batch_size") != 64
        or shared_replication.get("best_shared_id")
        not in shared_replication_records
    ):
        raise ValueError("groupwise shared-ID AIRV128 replication receipt drift")

    fresh_decision = values["fresh_selection_decision"]
    expected_fresh_no_id = select_fresh_no_id(shared_replication_records)
    expected_fresh_shared = shared_replication["best_shared_id"]
    fresh_passed, fresh_reasons = fresh_competitive(
        expected_fresh_shared, expected_fresh_no_id
    )
    expected_fresh_status = "selected" if fresh_passed else "not_selected"
    if (
        fresh_decision.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-fresh10-selection-v1"
        or fresh_decision.get("selection_source_sha256")
        != digest(sources["groupwise_shared_airv128_verification"])
        or set(fresh_decision.get("records", {}))
        != {"selected_no_id", "selected_shared"}
        or fresh_decision.get("records")
        != {
            "selected_no_id": expected_fresh_no_id,
            "selected_shared": expected_fresh_shared,
        }
        or fresh_decision.get("reasons") != fresh_reasons
        or fresh_decision.get("status") != expected_fresh_status
    ):
        raise ValueError("fresh-panel selection-decision receipt drift")
    fresh_verification = values.get("fresh_verification")
    if fresh_decision["status"] == "selected":
        if fresh_verification is None:
            raise ValueError("selected fresh-panel gate is missing verification")
        require_status("fresh_verification", fresh_verification, {"verified_complete"})
        if (
            fresh_verification.get("schema")
            != "nvarc-qwen2b-groupwise-shared-airv128-fresh10-verification-v1"
            or fresh_verification.get("task_ids")
            != [f"task_{index}" for index in range(31, 41)]
            or fresh_verification.get("prior_panels_disjoint") is not True
            or fresh_verification.get("fresh_task_ids_created_locally") is not True
            or fresh_verification.get("selection_source_sha256")
            != digest(sources["groupwise_shared_airv128_verification"])
            or {row["arm"] for row in fresh_verification.get("records", [])}
            != {"selected_no_id", "selected_shared"}
        ):
            raise ValueError("fresh-panel verification receipt drift")
    elif fresh_verification is not None:
        raise ValueError("not-selected fresh-panel gate unexpectedly has verification")

    lines = [
        "# Verified mdlARC and NVARC task-ID comparison",
        "",
        "All numbers below come from independently verified artifacts whose SHA256",
        "receipts are embedded in consolidated_results.json.",
        "",
        "## mdlARC",
        "",
        "| Evaluation | Exact score | Macro best-attempt cell accuracy |",
        "| --- | ---: | ---: |",
        f"| AIRV128 holdout30 | {score_text(baseline)} | {100 * baseline['macro_best_attempt_cell_accuracy']:.2f}% |",
        f"| TTT1000 + AIRV128 holdout30 | {score_text(mdl_ttt)} | {100 * mdl_ttt['macro_best_attempt_cell_accuracy']:.2f}% |",
        "",
        "### Lightweight checkpoint progression",
        "",
        "| Epoch | AIRV32 holdout30 exact | AIRV32 macro | TTT100 + AIRV32 first10 exact | TTT macro |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in checkpoint_curve:
        airv_score = row["airv32_holdout30"]["independent_score"]
        ttt_score = row["ttt100_airv32_first10"]["independent_score"]
        lines.append(
            f"| {row['epoch']} | {score_text(airv_score)} | "
            f"{100 * airv_score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{score_text(ttt_score)} | "
            f"{100 * ttt_score['macro_best_attempt_cell_accuracy']:.2f}% |"
        )
    lines.extend(
        [
        "",
        "### Epoch-400 local checkpoint diagnostic",
        "",
        "| Evaluation | Exact score | Macro best-attempt cell accuracy |",
        "| --- | ---: | ---: |",
        f"| TTT1000 + AIRV128 holdout30 | {score_text(checkpoint_ttt_score)} | "
        f"{100 * checkpoint_ttt_score['macro_best_attempt_cell_accuracy']:.2f}% |",
        "",
        f"The repeated first-ten prefix has {checkpoint_replay['canonical_output_identical_task_count']}/"
        f"{checkpoint_replay['task_count']} canonically identical task outputs. "
        f"Exact/query-hit stability: **{checkpoint_replay['exact_and_query_hit_stable']}**; "
        f"macro-cell delta: **{100 * checkpoint_replay['macro_best_attempt_cell_accuracy_delta']:+.3f} pp**.",
        f"The task-scoped-RNG replay probe is byte-identical: "
        f"**{task_rng_probe['submission_byte_identical']}**; canonical-identical: "
        f"**{task_rng_probe['submission_canonical_identical']}**; score-identical: "
        f"**{task_rng_probe['score_identical']}**.",
        "",
        "### Epoch-500 local full-panel diagnostic",
        "",
        "| Evaluation | Exact score | Macro best-attempt cell accuracy |",
        "| --- | ---: | ---: |",
        f"| TTT1000 + AIRV128 holdout30 | {score_text(checkpoint_ttt_e500_score)} | "
        f"{100 * checkpoint_ttt_e500_score['macro_best_attempt_cell_accuracy']:.2f}% |",
        "",
        "### High-fidelity checkpoint progression",
        "",
        "| Epoch | AIRV128 holdout30 exact | AIRV128 macro | TTT1000 + AIRV128 first10 exact | TTT macro |",
        "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in high_fidelity["epochs"]:
        airv_score = row["airv128"]["independent_score"]
        ttt_score = row["ttt1000_airv128"]["independent_score"]
        lines.append(
            f"| {row['epoch']} | {score_text(airv_score)} | "
            f"{100 * airv_score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{score_text(ttt_score)} | "
            f"{100 * ttt_score['macro_best_attempt_cell_accuracy']:.2f}% |"
        )
    midpoint_airv = midpoint["airv128"]["independent_score"]
    midpoint_ttt = midpoint["ttt1000_airv128"]["independent_score"]
    high_fidelity_epoch500 = next(
        row for row in high_fidelity["epochs"] if int(row["epoch"]) == 500
    )
    full_ttt_epoch500_receipt = checkpoint_ttt_e500_first10["evaluation"]
    full_ttt_epoch500_first10 = full_ttt_epoch500_receipt["independent_score"]
    aggregate_epoch500_score = high_fidelity_epoch500["ttt1000_airv128"]["independent_score"]
    if full_ttt_epoch500_first10 != aggregate_epoch500_score:
        raise ValueError("epoch-500 first10 score disagrees with high-fidelity aggregate")
    lines.extend(
        [
            "",
            "### Epoch-550 midpoint",
            "",
            "| Epoch | AIRV128 holdout30 exact | AIRV128 macro | TTT1000 + AIRV128 first10 exact | TTT macro |",
            "| ---: | ---: | ---: | ---: | ---: |",
            f"| 550 | {score_text(midpoint_airv)} | "
            f"{100 * midpoint_airv['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{score_text(midpoint_ttt)} | "
            f"{100 * midpoint_ttt['macro_best_attempt_cell_accuracy']:.2f}% |",
            "",
            "### Epoch-500 task-embedding-only TTT control",
            "",
            "| TTT scope | AdamW LR | Exact | Macro cell | Runtime |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Full model | `1e-4` | {score_text(full_ttt_epoch500_first10)} | "
            f"{100 * full_ttt_epoch500_first10['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{full_ttt_epoch500_receipt['elapsed_seconds']:.2f} s |",
            f"| Task embedding only | `1e-4` | {score_text(task_embedding_lr1e4_score)} | "
            f"{100 * task_embedding_lr1e4_score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{task_embedding_lr1e4['elapsed_seconds']:.2f} s |",
            f"| Task embedding only | `1e-3` | {score_text(task_embedding_lr1e3_score)} | "
            f"{100 * task_embedding_lr1e3_score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{task_embedding_lr1e3['elapsed_seconds']:.2f} s |",
            "",
            "This is an exploratory control on an already-scored first-ten panel, not a private-test recipe selection. "
            f"The independently tuned embedding-only arm is "
            f"{100 * (full_ttt_epoch500_first10['macro_best_attempt_cell_accuracy'] - task_embedding_lr1e3_score['macro_best_attempt_cell_accuracy']):.2f} pp "
            "below full-weight TTT while using only the task embedding as trainable state.",
        ]
    )
    lines.extend(
        [
        "",
        "## NVARC continuation selection",
        "",
        f"- Safe common GH200 physical batch: **{memory['selected_batch_size']}**.",
        f"- Selected continuation model LR: **{lr['model_learning_rate']}**.",
        f"- Selected continuation ID LR: **{lr['best_id_learning_rate']}**.",
        f"- Selected ID arm versus its deterministic no-ID trace: mean loss delta "
        f"**{selected_paired_loss['mean']:+.8f}**, last-20 delta "
        f"**{selected_paired_loss['last_20_mean']:+.8f}**, with lower ID-arm loss on "
        f"**{selected_paired_loss['id_lower_loss_steps']}/100** steps. These are training-loss "
        "diagnostics only; downstream exact and partial accuracy determine whether the ID channel helps.",
        f"- Local independently selected ID arm: **{best_factorized_id['arm']}** "
        f"(LR {best_factorized_id['prompt_learning_rate']:g}, "
        f"{best_factorized_id['prompt_steps']} ID-only steps).",
        f"- AIRV128-confirmed shared task-ID arm: **{best_shared_airv128['arm']}** "
        f"(LR {best_shared_airv128['prompt_learning_rate']:g}, "
        f"{best_shared_airv128['prompt_steps']} ID-only steps, fixed four-view TTT stream, "
        "decode batch 64).",
        f"- Largest byte-identical decode batch: **{decode['selected_decode_batch_size']}** "
        f"({decode['selected_decode_speedup_vs_batch1']:.2f}x vs batch 1).",
        f"- Largest canonical generated-token-identical decode batch: "
        f"**{decode['largest_generated_token_identical_batch']}**.",
        f"- Largest evaluation-score-identical decode batch: "
        f"**{decode['largest_evaluation_score_identical_batch']}** "
        f"({decode['evaluation_score_identical_speedup_vs_batch1']:.2f}x vs batch 1).",
        "",
        "## Compute accounting",
        "",
        f"- mdlARC pretraining: **{mdl_training['epochs']} epochs**, physical batch "
        f"**{mdl_training['batch_size']}**, elapsed **{mdl_training['training_elapsed_seconds'] / 3600:.2f} h**, "
        f"peak allocated VRAM **{mdl_training['peak_gpu_allocated_bytes'] / 2**30:.2f} GiB**.",
        f"- Each Qwen2B continuation arm: **{matched_training['steps']} optimizer steps**, "
        f"physical batch **{matched_training['batch_size']}**, **{matched_compute['examples_seen_total']:,} examples**, "
        f"and **{matched_compute['tokens_seen_total']:,} non-padding prompt-plus-target tokens** "
        "(loss remains assistant-target-only).",
        f"- No-ID continuation: **{training_compute['none']['elapsed_seconds_total'] / 3600:.2f} h**, "
        f"**{training_compute['none']['examples_per_second']:.2f} examples/s**, peak allocated "
        f"**{training_compute['none']['peak_allocated_bytes'] / 2**30:.2f} GiB**. Factorized continuation: "
        f"**{training_compute['factorized']['elapsed_seconds_total'] / 3600:.2f} h**, "
        f"**{training_compute['factorized']['examples_per_second']:.2f} examples/s**, peak allocated "
        f"**{training_compute['factorized']['peak_allocated_bytes'] / 2**30:.2f} GiB**, with "
        f"**{training_compute['factorized']['extra_conditioning_parameters']:,}** additional ID/projection parameters.",
        f"- Short continuation episode-ID reuse: **{short_reuse['repeat_draws']:,}/{short_reuse['episode_draws']:,} repeat draws** "
        f"(**{100 * short_reuse['repeat_draw_fraction']:.2f}%**).",
        f"- Long continuation episode-ID reuse: **{long_reuse['repeat_draws']:,}/{long_reuse['episode_draws']:,} repeat draws** "
        f"(**{100 * long_reuse['repeat_draw_fraction']:.2f}%**). Most reusable ID-channel training signal therefore comes from recurring family IDs and the shared projection, not exact augmentation-instance rows.",
        "- The Qwen no-ID and factorized continuation arms are exactly matched on data stream, tokens, steps, batch, base-model parameters, and model LR, but are not exact-FLOP matched because the factorized arm trains additional sparse ID rows and a projection. "
        "mdlARC versus Qwen is not compute matched because architecture, examples, optimizer, and adaptation budgets differ; "
        "that cross-family comparison is outcome-only.",
        "",
        "## Local NVARC input-only TTT",
        "",
        "### No support and no TTT",
        "",
        "| Arm | Exact | Query-weighted best-attempt cell accuracy | Runtime |",
        "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(zero_support_rows, key=lambda item: int(item["views"])):
        zero_score = row["score"]
        lines.append(
            f"| Zero support, AIRV{row['views']} | "
            f"{zero_score['task_hits']}/{zero_score['total_tasks']} | "
            f"{100 * zero_score['query_weighted_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['elapsed_seconds']:.2f} s |"
        )
    lines.extend(
        [
        "",
        "Every zero-support task records zero optimizer steps and zero consumed support examples. "
        "This differs from the no-ID arms below, which omit supports from the visible query prompt "
        "but use demonstrations for LoRA TTT.",
        "Both zero-support arms are score-identical to the literal input-copy baseline; the unadapted "
        "model adds no measurable value on this panel.",
        "",
        "### Support-trained input-only TTT",
        "",
        "| Arm | Exact | Exact tasks | Macro cell | TTT seconds |",
        "| --- | ---: | --- | ---: | ---: |",
        f"| AIRV128 {shared_airv128_controls['none']['arm']} | {shared_airv128_controls['none']['task_hits']}/{shared_airv128_controls['none']['total_tasks']} | "
        f"{task_ids_text(shared_airv128_controls['none'])} | "
        f"{100 * shared_airv128_controls['none']['macro_best_attempt_cell_accuracy']:.2f}% | {shared_airv128_controls['none']['ttt_seconds']:.1f} |",
        f"| AIRV128 {best_shared_airv128['arm']} | {best_shared_airv128['task_hits']}/{best_shared_airv128['total_tasks']} | "
        f"{task_ids_text(best_shared_airv128)} | "
        f"{100 * best_shared_airv128['macro_best_attempt_cell_accuracy']:.2f}% | {best_shared_airv128['ttt_seconds']:.1f} |",
        f"| AIRV128 {shared_airv128_controls['factorized']['arm']} | {shared_airv128_controls['factorized']['task_hits']}/{shared_airv128_controls['factorized']['total_tasks']} | "
        f"{task_ids_text(shared_airv128_controls['factorized'])} | "
        f"{100 * shared_airv128_controls['factorized']['macro_best_attempt_cell_accuracy']:.2f}% | {shared_airv128_controls['factorized']['ttt_seconds']:.1f} |",
        "",
        f"Shared ID gains versus no ID: **{', '.join(sorted(local_airv128_solve_sets['shared'] - local_airv128_solve_sets['no_id'])) or 'none'}**; "
        f"loses: **{', '.join(sorted(local_airv128_solve_sets['no_id'] - local_airv128_solve_sets['shared'])) or 'none'}**. "
        f"Shared versus factorized symmetric difference: **{', '.join(sorted(local_airv128_solve_sets['shared'] ^ local_airv128_solve_sets['factorized'])) or 'none'}**.",
        "",
        "### Shared task-ID LR/stopping frontier (AIRV4 screen)",
        "",
        "All 20 shared-ID predictions were finalized before labels were opened. The two "
        "control arms rerun no-ID and the previously selected factorized recipe with the "
        "same AIRV4 decode batch of 64.",
        "",
        "| Prompt LR | ID updates/task | Exact | Macro cell | TTT seconds |",
        "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in shared_records:
        if row["mode"] != "shared":
            continue
        lines.append(
            f"| {row['prompt_learning_rate']:g} | {row['prompt_steps']} | "
            f"{row['task_hits']}/{row['total_tasks']} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "### Shared task-ID LR/stopping confirmation (AIRV128)",
            "",
            "The full 22-arm confirmation holds TTT to the exact four-view training stream "
            "used above and expands only decoding to 128 views. Per-task stream hashes and "
            "bounded final-loss replay checks verify that AIRV128 did not silently alter adaptation. "
            "A pre-label amendment widened only the numerically nondeterministic terminal-loss "
            "sanity bound to 15%/0.03; prediction, scoring, and selection rules were unchanged.",
            "",
            "| Prompt LR | ID updates/task | Exact | Exact tasks | Macro cell | TTT seconds | Decode seconds |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in shared_airv128_records:
        if row["mode"] != "shared":
            continue
        lines.append(
            f"| {row['prompt_learning_rate']:g} | {row['prompt_steps']} | "
            f"{row['task_hits']}/{row['total_tasks']} | "
            f"{task_ids_text(row)} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.1f} | {row['decode_seconds']:.1f} |"
        )
    lines.extend(
        [
        "",
        "### Group-10 learning-rate frontier",
        "",
        "| Arm | LoRA LR | Exact | Macro cell | TTT seconds |",
        "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in values["group10_lora_verification"]["records"]:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {row['lora_learning_rate']:g} | "
            f"{score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} |"
        )
    lines.extend(
        [
        "",
        "### First disjoint groupwise confirmation",
        "",
        "| Arm | Group | LoRA LR | Exact | Macro cell | TTT seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in group_confirmation["records"]:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {row['task_group_size']} | "
            f"{row['lora_learning_rate']:g} | "
            f"{score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} |"
        )
    lines.extend(
        [
        "",
        "### Arm-specific total-TTT horizon",
        "",
        "The no-ID and factorized-ID families select their total LoRA-update horizon independently. "
        "Factorized ID rows update for at most eight steps; LoRA follows the listed total horizon.",
        "",
        "| Family | Total steps | LoRA LR | ID steps | Exact | Macro cell | TTT seconds | Selected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in sorted(
        horizon["records"],
        key=lambda item: (
            bool(item["prompt_enabled"]),
            float(item["lora_learning_rate"]),
            int(item["total_steps"]),
        ),
    ):
        family = "factorized" if row["prompt_enabled"] else "no ID"
        family_key = "factorized" if row["prompt_enabled"] else "no_id"
        score = row["score"]
        selected = "yes" if horizon_best[family_key] == row["arm"] else ""
        lines.append(
            f"| {family} | {row['total_steps']} | {row['lora_learning_rate']:g} | "
            f"{row['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} | {selected} |"
        )
    lines.extend(
        [
        "",
        "### Second untouched horizon confirmation",
        "",
        "| Selected family recipe | Total steps | LoRA LR | ID steps | Exact | Macro cell | TTT seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in horizon_confirmation["records"]:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {row['total_steps']} | {row['lora_learning_rate']:g} | "
            f"{row['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"On the development panel, the selected recipes share exact solves on "
            f"**{', '.join(sorted(horizon_no_id_tasks & horizon_factorized_tasks)) or 'none'}**; "
            f"no-ID-only solves are **{', '.join(sorted(horizon_no_id_tasks - horizon_factorized_tasks)) or 'none'}**, "
            f"and factorized-only solves are **{', '.join(sorted(horizon_factorized_tasks - horizon_no_id_tasks)) or 'none'}**.",
            f"On the disjoint confirmation, task-level best-cell outputs differ on "
            f"**{', '.join(confirmation_task_differences) or 'no tasks'}**. The no-ID arm solves "
            f"**{task_ids_text(confirmation_no_id['score'])}**; the factorized arm solves "
            f"**{task_ids_text(confirmation_factorized['score'])}**. This makes solve-set "
            "robustness, rather than development-panel speed alone, part of the final conclusion. "
            "A single discordant exact task on a ten-task confirmation panel is not enough to "
            "claim either recipe is generally more accurate.",
        ]
    )
    lines.extend(
        [
            "",
            "### Matched group-10 AIRV128 replication",
            "",
            "This panel had been scored by an earlier experiment, so it is used for "
            "recipe selection and replication rather than described as untouched confirmation.",
            "",
            "| Arm | Mode | Total steps | ID steps | Exact | Macro cell | TTT seconds | Decode seconds |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in shared_replication_records:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {row['mode']} | {row['global_optimizer_updates']} | "
            f"{row['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} | {row['decode_seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "### Fresh tasks31-40 shared-ID gate",
            "",
            f"The preregistered competitiveness gate status is **{fresh_decision['status']}**. "
            "Selection uses only the verified replication receipt; task labels from tasks31-40 "
            "are not used to choose the recipes.",
        ]
    )
    if fresh_verification is not None:
        lines.extend(
            [
                "",
                "| Selected arm | Mode | Total steps | ID steps | Exact | Macro cell | TTT seconds | Decode seconds |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in fresh_verification["records"]:
            score = row["score"]
            lines.append(
                f"| {row['arm']} | {row['mode']} | {row['total_steps']} | "
                f"{row['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
                f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
                f"{row['ttt_seconds']:.2f} | {row['decode_seconds']:.2f} |"
            )
    else:
        lines.extend(
            [
                "",
                "The shared-ID recipe did not satisfy the frozen quality/efficiency criterion, "
                "so no tasks31-40 predictions were generated.",
            ]
        )
    lines.extend(
        [
        "",
        "### Fixed 64 examples per task",
        "",
        "| Arm | Batch | Updates/task | Exact | Macro cell | Examples/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(fixed_rows, key=lambda item: (item["arm"].split("_b")[0], item["batch_size"])):
        lines.append(
            f"| {row['arm']} | {row['batch_size']} | {row['updates_per_task']} | "
            f"{row['task_hits']}/{row['total_tasks']} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_examples_per_second']:.2f} |"
        )
    lines.extend(
        [
            "",
            "### Fixed 64 optimizer updates per task",
            "",
            "| Arm | Batch | Examples/task | Exact | Macro cell | Examples/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(update_rows, key=lambda item: (item["arm"].split("_b")[0], item["batch_size"])):
        lines.append(
            f"| {row['arm']} | {row['batch_size']} | {row['examples_per_task']} | "
            f"{row['task_hits']}/{row['total_tasks']} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_examples_per_second']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## NVARC 500-step development gate",
            "",
            "| Arm | Exact | Macro cell |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in short_rows:
        lines.append(
            f"| {row['arm']} | {row['task_hits']}/{row['total_tasks']} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## NVARC 5,000-step ARC-2 holdout30",
            "",
            "| Arm | TTT batch | Examples/task | Updates/task | Exact | Exact tasks | Macro cell | TTT seconds | Decode seconds |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in long_rows:
        lines.append(
            f"| {row['arm']} | {row['train_batch_size']} | "
            f"{int(row['support_examples_consumed']) // int(row['total_tasks'])} | "
            f"{int(row['optimizer_steps']) // int(row['total_tasks'])} | "
            f"{row['task_hits']}/{row['total_tasks']} | "
            f"{task_ids_text(row)} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.1f} | {row['decode_seconds']:.1f} |"
        )
    original_b1 = long_by_arm["original_no_id_b1"]
    original_zero_support = long_by_arm["original_no_id_zero_support"]
    continued_no_id_zero_support = long_by_arm["continued_no_id_zero_support"]
    factorized_model_zero_support = long_by_arm[
        "continued_factorized_model_no_id_zero_support"
    ]
    continued_no_id_b1 = long_by_arm["continued_no_id_b1"]
    factorized_model_no_id_b1 = long_by_arm["continued_factorized_model_no_id_b1"]
    factorized_fresh_b1 = long_by_arm["continued_factorized_b1_fresh_ids"]
    continued_no_id_b16 = long_by_arm["continued_no_id_b16_dev_selected"]
    factorized_fresh_b16 = long_by_arm["continued_factorized_b16_dev_selected_fresh_ids"]
    no_id_zero_exact_delta = (
        continued_no_id_zero_support["task_hits"] - original_zero_support["task_hits"]
    )
    no_id_zero_macro_delta = 100 * (
        continued_no_id_zero_support["macro_best_attempt_cell_accuracy"]
        - original_zero_support["macro_best_attempt_cell_accuracy"]
    )
    factorized_zero_exact_delta = (
        factorized_model_zero_support["task_hits"]
        - continued_no_id_zero_support["task_hits"]
    )
    factorized_zero_macro_delta = 100 * (
        factorized_model_zero_support["macro_best_attempt_cell_accuracy"]
        - continued_no_id_zero_support["macro_best_attempt_cell_accuracy"]
    )
    lines.extend(
        [
            "",
            "### Confirm30 contrasts",
            "",
            "Every support-trained batch-1 and batch-16 arm consumes the same 64 TTT examples per task. "
            "Batch 1 performs 64 optimizer updates per task; batch 16 performs four. Runtime and accuracy "
            "therefore measure the practical high-batch tradeoff, not update-matched training.",
            "",
            f"- Continued no-ID model versus original model with zero support/zero updates: "
            f"**{no_id_zero_exact_delta:+d} exact tasks**, "
            f"**{no_id_zero_macro_delta:+.2f} pp macro**.",
            f"- Factorized-pretrained versus no-ID-pretrained model with IDs disabled and zero support/zero updates: "
            f"**{factorized_zero_exact_delta:+d} exact**, "
            f"**{factorized_zero_macro_delta:+.2f} pp macro**.",
            f"- Continued no-ID model versus original no-ID model at batch 1: "
            f"**{continued_no_id_b1['task_hits'] - original_b1['task_hits']:+d} exact tasks**, "
            f"**{100 * (continued_no_id_b1['macro_best_attempt_cell_accuracy'] - original_b1['macro_best_attempt_cell_accuracy']):+.2f} pp macro**.",
            f"- Factorized-pretrained model with IDs disabled versus matched no-ID continuation at batch 1: "
            f"**{factorized_model_no_id_b1['task_hits'] - continued_no_id_b1['task_hits']:+d} exact**, "
            f"**{100 * (factorized_model_no_id_b1['macro_best_attempt_cell_accuracy'] - continued_no_id_b1['macro_best_attempt_cell_accuracy']):+.2f} pp macro**.",
            f"- Fresh projected IDs versus the same factorized model with IDs disabled at batch 1: "
            f"**{factorized_fresh_b1['task_hits'] - factorized_model_no_id_b1['task_hits']:+d} exact**, "
            f"**{100 * (factorized_fresh_b1['macro_best_attempt_cell_accuracy'] - factorized_model_no_id_b1['macro_best_attempt_cell_accuracy']):+.2f} pp macro**.",
            f"- No-ID batch 16 versus batch 1: **{continued_no_id_b1['ttt_seconds'] / continued_no_id_b16['ttt_seconds']:.2f}x TTT speedup**, "
            f"**{continued_no_id_b16['task_hits'] - continued_no_id_b1['task_hits']:+d} exact**, "
            f"**{100 * (continued_no_id_b16['macro_best_attempt_cell_accuracy'] - continued_no_id_b1['macro_best_attempt_cell_accuracy']):+.2f} pp macro**.",
            f"- Fresh-ID batch 16 versus fresh-ID batch 1: **{factorized_fresh_b1['ttt_seconds'] / factorized_fresh_b16['ttt_seconds']:.2f}x TTT speedup**, "
            f"**{factorized_fresh_b16['task_hits'] - factorized_fresh_b1['task_hits']:+d} exact**, "
            f"**{100 * (factorized_fresh_b16['macro_best_attempt_cell_accuracy'] - factorized_fresh_b1['macro_best_attempt_cell_accuracy']):+.2f} pp macro**.",
            "",
            "### Reproducible private prediction recipe",
            "",
            f"Development-selected arm: **{private_selection['development_selected_arm']}**; "
            f"conditioning mode **{private_recipe['conditioning_mode']}**; TTT batch "
            f"**{private_recipe['train_batch_size']}**; LoRA LR "
            f"**{private_recipe['lora_learning_rate']:g}**; ID LR "
            f"**{private_recipe['prompt_learning_rate']:g}**; ID updates capped at "
            f"**{private_recipe['prompt_steps']}**. The selection uses development labels only. "
            "The frozen model, optional projection, and implementation hashes are retained in "
            "`consolidated_results.json`; private prediction accepts challenges but no solutions.",
        ]
    )
    lines.extend(
        [
            "",
            "## Audit conclusions",
            "",
            "- Holdout/private predictions use challenge-only prompts; labels are opened only after finalized submissions.",
            "- The reusable private prediction wrapper accepts no solutions path, scrubs the `SOLUTIONS` environment variable, and is paired with a verifier that accepts only the run root. Their exact code hashes are recorded in the consolidated JSON.",
            "- Pretraining task/augmentation tables remain audit-only. Evaluation reuses at most the shared projection and creates fresh task-local IDs.",
            "- No-ID and factorized continuation arms use matched streams, steps, physical batches, and model learning rates.",
            "- Exact augmentation-instance IDs are correctly shared by support pairs within an episode, but recur rarely; conclusions do not overstate this as a strong test of repeatedly trained augmentation residuals.",
            f"- The full **{visible_corpus['rows']:,}-row** rebuilt-v2 scan found zero exact or D4/color-canonical visible demonstration-pair overlaps for ARC-1.5 Hard100 tasks 31-60. This does not prove generator-family independence; the final comparison therefore uses the explicitly excluded ARC-2 holdout30.",
            f"- A second full **{arc2_corpus['rows']:,}-row** scan found zero exact or D4/color-canonical visible demonstration-pair overlaps for all {arc2_summary['training_pairs']} ARC-2 holdout30 visible training demonstrations.",
            "- Base-checkpoint caveat: step 17,800 used a validation split covering all 120 ARC-2 evaluation IDs, including all 30 holdout IDs. Relative arms remain matched, but absolute holdout30 accuracy is not presented as a pristine never-observed estimate.",
            "- Cross-family mdlARC versus Qwen scores are not described as compute matched.",
            "- The lightweight and high-fidelity checkpoint curves, epoch-550 midpoint, epoch-400 and epoch-500 full replays, task-embedding-only LR controls, task-RNG probe, zero-support control, fixed-example, update-matched, ID-stop, AIRV4 screen, fixed-stream AIRV128 confirmation, decode, short-gate, and confirm30 artifacts are all present in the JSON bundle.",
            "",
        ]
    )
    atomic_text(output / "REPORT.md", "\n".join(lines))
    (output / "VERIFY_COMPLETE").touch()
    print(json.dumps({"status": "verified_complete", "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
