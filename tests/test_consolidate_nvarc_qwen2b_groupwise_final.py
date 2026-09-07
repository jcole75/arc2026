from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import consolidate_nvarc_qwen2b_groupwise_final as consolidate  # noqa: E402


def write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return path


def test_consolidates_verified_frontier_and_complementarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    score = {
        "exact_task_count": 2,
        "task_count": 30,
        "macro_best_attempt_cell_accuracy": 0.6,
        "exact_tasks": ["task_1", "task_new"],
    }
    mdl = write_json(
        tmp_path / "mdl.json",
        {
            "status": "verified_complete",
            "baseline_airv128": {"independent_score": {"score": 0}},
            "ttt1000_airv128": {"independent_score": {"score": 0.5}},
        },
    )
    long_run = write_json(tmp_path / "long.json", {"status": "verified"})
    selection = write_json(
        tmp_path / "selection.json",
        {
            "status": "verified",
            "source_hashes": {
                "selector_sha256": consolidate.sha256(
                    ROOT / "scripts" / "select_nvarc_qwen2b_independent_groupwise_horizons.py"
                )
            },
            "task_ids": [f"task_{index}" for index in range(30)],
            "no_id": {"endpoint_bracketed": True, "steps": 512, "lora_learning_rate": 0.002, "records": [{"arm": "no_id_s512", "steps": 512, "score": {"exact_task_count": 0, "macro_best_attempt_cell_accuracy": 0.4012}, "ttt_seconds": 20, "valid_decode_views": 0, "requested_decode_views": 3840}]},
            "fresh_id": {"endpoint_bracketed": True, "steps": 96, "prompt_steps": 8, "lora_learning_rate": 0.002, "prompt_learning_rate": 0.03, "records": [{"arm": "factorized_s96", "steps": 96, "score": {"exact_task_count": 2, "macro_best_attempt_cell_accuracy": 0.61}, "ttt_seconds": 8}]},
        },
    )
    frontier_root = tmp_path / "frontier"
    analysis = write_json(
        frontier_root / "analysis.json",
        {
            "status": "complete",
            "selected_arm": "continued_factorized_fresh_projected_ids",
            "records": [
                {
                    "arm": "continued_factorized_fresh_projected_ids",
                    "ttt_seconds": 100.0,
                    "decode_seconds": 50.0,
                }
            ],
        },
    )
    frontier = write_json(
        frontier_root / "verification" / "final_verification.json",
        {
            "status": "verified",
            "selected_arm": "continued_factorized_fresh_projected_ids",
            "scores": {"continued_factorized_fresh_projected_ids": score},
            "independent_horizons": {
                "no_id": {"steps": 512, "lora_learning_rate_group30": 0.002},
                "fresh_id": {"steps": 96, "prompt_steps": 8, "lora_learning_rate_group30": 0.002, "prompt_learning_rate_group30": 0.03},
            },
            "analysis_sha256": consolidate.sha256(analysis),
        },
    )
    native = write_json(
        tmp_path / "native.json",
        {
            "schema": "nvarc-native-full-support-full30-independent-verification-v1",
            "status": "verified",
            "native_seconds_per_task": 10.0,
            "independent_score": {
                "exact_task_count": 2,
                "task_count": 30,
                "macro_best_attempt_cell_accuracy": 0.7,
                "exact_tasks": ["task_1", "task_native"],
            },
        },
    )
    private_files = {}
    for filename in (
        "run_nvarc_qwen2b_groupwise_private_prediction.sh",
        "verify_nvarc_qwen2b_groupwise_private_prediction.py",
    ):
        private_files[filename] = consolidate.sha256(ROOT / "scripts" / filename)
    private = write_json(
        tmp_path / "private.json",
        {"verification": {"private_replay_staged_label_free": True}, "files": private_files},
    )
    local_source = write_json(tmp_path / "local-source.json", {"status": "verified"})
    local_row = {
        "arm": "fixture",
        "mode": "factorized",
        "exact_task_count": 1,
        "task_count": 5,
        "macro_best_attempt_cell_accuracy": 0.5,
        "exact_tasks": ["task_1"],
        "ttt_seconds": 1.0,
        "decode_seconds": 2.0,
        "prompt_steps": 8,
        "prompt_learning_rate": 0.03,
        "lora_learning_rate": 0.002,
    }
    local_evidence = write_json(
        tmp_path / "local-evidence.json",
        {
            "schema": "nvarc-qwen2b-local-taskid-evidence-bundle-v1",
            "status": "verified_complete",
            "sealer_sha256": consolidate.sha256(
                ROOT / "scripts" / "seal_nvarc_qwen2b_local_taskid_evidence.py"
            ),
            "sources": {
                name: {
                    "path": str(local_source.resolve()),
                    "sha256": consolidate.sha256(local_source),
                }
                for name in (
                    "id_stop_verification",
                    "id_stop_selection",
                    "shared_airv128_verification",
                    "groupwise_full30_verification",
                    "groupwise_replication_verification",
                )
            },
            "label_safety": {
                "all_source_receipts_verified_before_sealing": True,
                "source_solution_hashes_preserved": True,
                "no_predictions_or_scores_recomputed": True,
            },
            "task_local_airv4_selected": {"factorized_id": local_row},
            "task_local_airv128_selected": {"factorized_id": local_row},
            "groupwise_full30_airv128": {"factorized_id": local_row},
            "groupwise_disjoint10_airv128_best_shared": local_row,
        },
    )
    checkpoint = write_json(
        tmp_path / "checkpoint.json",
        {
            "schema": "nvarc-qwen2b-checkpoint-freshid-dev10-verification-v1",
            "status": "verified",
            "checkpoint_step": 2000,
            "selected_arm": "checkpoint2000_factorized_model_fresh_projected_ids",
            "scores": {},
        },
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "consolidate",
            "--mdl-verification", str(mdl),
            "--long-verification", str(long_run),
            "--horizon-selection", str(selection),
            "--frontier-verification", str(frontier),
            "--native-full-support-verification", str(native),
            "--private-staging", str(private),
            "--local-evidence", str(local_evidence),
            "--checkpoint-verification", str(checkpoint),
            "--output-root", str(output),
        ],
    )
    assert consolidate.main() == 0
    result = json.loads((output / "consolidated_results.json").read_text())
    comparison = result["full_support_comparison"]
    assert comparison["end_to_end_speedup_vs_native"] == pytest.approx(2.0)
    assert comparison["groupwise_only_exact_tasks"] == ["task_new"]
    assert comparison["native_only_exact_tasks"] == ["task_native"]
    assert comparison["beats_full_support_on_any_declared_axis"] is True
    assert result["private_replay"]["actual_private_score_claimed"] is False
    assert (output / "CONSOLIDATION_COMPLETE").is_file()
    report = (output / "consolidated_report.md").read_text()
    assert "### Task-local AIRV4 selected controls" in report
    assert "### Groupwise full30 AIRV128 controls" in report
    assert "### Disjoint10 AIRV128 shared-ID replication" in report
    assert "| `factorized_id` | 1/5 | 50.00% | 1.00 | 2.00 | 3.00 |" in report
    assert "| `no_id:no_id_s512` | 512 | 0/30 | fallback 40.12% | 0/3840 | 20.00 |" in report
    assert "it is not decoded model quality" in report

    weakened = json.loads(local_evidence.read_text())
    weakened["sources"].pop("groupwise_replication_verification")
    write_json(local_evidence, weakened)
    with pytest.raises(ValueError, match="local evidence source coverage drift"):
        consolidate.main()

    weakened["sources"]["groupwise_replication_verification"] = {
        "path": str(local_source.resolve()),
        "sha256": consolidate.sha256(local_source),
    }
    weakened["label_safety"]["no_predictions_or_scores_recomputed"] = False
    write_json(local_evidence, weakened)
    with pytest.raises(ValueError, match="local evidence label-safety receipt drift"):
        consolidate.main()
