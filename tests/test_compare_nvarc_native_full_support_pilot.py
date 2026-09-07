from __future__ import annotations

import json
from pathlib import Path
import sys

from scripts import compare_nvarc_native_full_support_pilot as compare


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_comparison_reports_unique_solves_and_throughput(tmp_path: Path, monkeypatch) -> None:
    native_score = tmp_path / "native_score.json"
    native_summary = tmp_path / "native_summary.json"
    gpu_samples = tmp_path / "gpu.csv"
    native_log = tmp_path / "native.log"
    analysis = tmp_path / "analysis.json"
    output = tmp_path / "comparison.json"
    markdown = tmp_path / "comparison.md"
    write_json(
        native_score,
        {
            "status": "complete",
            "solutions_opened_after_prediction_audit": True,
            "score": {
                "exact_tasks": ["a"],
                "exact_task_count": 1,
                "task_count": 2,
                "macro_best_attempt_cell_accuracy": 0.75,
                "per_task": {
                    "a": {"solved": True, "queries": [{"best": 1.0}]},
                    "b": {"solved": False, "queries": [{"best": 0.5}]},
                },
            },
        },
    )
    write_json(
        native_summary,
        {"prediction_only": True, "score": None, "elapsed_seconds": 20.0},
    )
    gpu_samples.write_text("2026/01/01 00:00:00, 90, 12000, 24576, 200\n", encoding="utf-8")
    native_log.write_text(
        "[Rank 0] training stats for group [a]: TrainOutput(global_step=32, training_loss=0.1, "
        "metrics={'train_runtime': 4.0, 'total_flos': 100.0})\n"
        "[Rank 0] training stats for group [b]: TrainOutput(global_step=32, training_loss=0.2, "
        "metrics={'train_runtime': 6.0, 'total_flos': 200.0})\n",
        encoding="utf-8",
    )
    write_json(
        analysis,
        {
            "status": "complete",
            "records": [
                {
                    "arm": "factorized",
                    "ttt_seconds": 12.0,
                    "decode_seconds": 8.0,
                    "peak_ttt_allocated_bytes": 2**30,
                    "peak_decode_allocated_bytes": 2**29,
                    "score": {
                        "task_count": 10,
                        "per_task": {
                            "a": {"solved": False, "queries": [{"best": 0.5}]},
                            "b": {"solved": True, "queries": [{"best": 1.0}]},
                        },
                    },
                }
            ],
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--native-score",
            str(native_score),
            "--native-summary",
            str(native_summary),
            "--native-gpu-samples",
            str(gpu_samples),
            "--native-log",
            str(native_log),
            "--input-analysis",
            str(analysis),
            "--output",
            str(output),
            "--markdown-output",
            str(markdown),
        ],
    )
    assert compare.main() == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    record = result["records"][0]
    assert record["input_unique_exact_tasks"] == ["b"]
    assert record["native_unique_exact_tasks"] == ["a"]
    assert record["union_exact_task_count"] == 2
    assert record["input_throughput_speedup_vs_native"] == 5.0
    assert result["native"]["nvidia_peak_used_mib"] == 12000
    assert result["native"]["training"]["optimizer_steps"] == 64
    assert result["native"]["training"]["total_flos"] == 300.0
    assert markdown.is_file()


def test_native_training_receipts_parse_live_puzzle_format(tmp_path: Path) -> None:
    native_log = tmp_path / "native.log"
    native_log.write_text(
        "[Rank 0] training stats for puzzle task_1: "
        "TrainOutput(global_step=256, training_loss=0.000872993899974972, "
        "metrics={'train_runtime': 170.8238, 'train_samples_per_second': 1.499, "
        "'total_flos': 6061065693204480.0, 'train_loss': 0.000872993899974972})\n"
        "[Rank 0] training stats for puzzle task_2: "
        "TrainOutput(global_step=256, training_loss=0.0015793630154803395, "
        "metrics={'train_runtime': 140.735, 'total_flos': 5202902699212800.0})\n",
        encoding="utf-8",
    )

    result = compare.native_training_receipts(native_log, ["task_1", "task_2"])

    assert result["optimizer_steps"] == 512
    assert result["train_runtime"] == 311.5588
    assert result["total_flos"] == 11263968392417280.0
    assert result["per_task"][0]["task_id"] == "task_1"


def test_native_receipts_combine_partition_logs_and_gpu_samples(tmp_path: Path) -> None:
    first_log, second_log = tmp_path / "first.log", tmp_path / "second.log"
    first_log.write_text(
        "training stats for puzzle task_1: TrainOutput(global_step=2, training_loss=0.1, "
        "metrics={'train_runtime': 3.0, 'total_flos': 4.0})\n",
        encoding="utf-8",
    )
    second_log.write_text(
        "training stats for puzzle task_2: TrainOutput(global_step=5, training_loss=0.2, "
        "metrics={'train_runtime': 6.0, 'total_flos': 7.0})\n",
        encoding="utf-8",
    )
    receipt = compare.native_training_receipts([first_log, second_log], ["task_1", "task_2"])
    assert receipt["optimizer_steps"] == 7
    assert receipt["train_runtime"] == 9.0
    assert receipt["total_flos"] == 11.0

    first_gpu, second_gpu = tmp_path / "first.csv", tmp_path / "second.csv"
    first_gpu.write_text("time, 90, 12000, 24576, 200\n", encoding="utf-8")
    second_gpu.write_text("time, 90, 13000, 24576, 200\n", encoding="utf-8")
    assert compare.peak_gpu_used_mib([first_gpu, second_gpu]) == 13000


def test_native_training_receipts_accept_natural_logs_with_lexical_score_order(
    tmp_path: Path,
) -> None:
    native_log = tmp_path / "native.log"
    native_log.write_text(
        "training stats for puzzle task_2: TrainOutput(global_step=2, training_loss=0.1, "
        "metrics={'train_runtime': 3.0, 'total_flos': 4.0})\n"
        "training stats for puzzle task_10: TrainOutput(global_step=5, training_loss=0.2, "
        "metrics={'train_runtime': 6.0, 'total_flos': 7.0})\n",
        encoding="utf-8",
    )

    receipt = compare.native_training_receipts(native_log, ["task_10", "task_2"])

    assert [row["task_id"] for row in receipt["per_task"]] == ["task_10", "task_2"]
