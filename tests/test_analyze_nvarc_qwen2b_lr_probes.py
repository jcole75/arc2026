from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_nvarc_qwen2b_lr_probes.py"


def write_result(root: Path, mode: str, model_lr: float, id_lr: float, loss: float) -> None:
    arm = root / f"{mode}_{model_lr}_{id_lr}"
    arm.mkdir()
    payload = {
        "status": "complete",
        "mode": mode,
        "batch_size": 32,
        "steps": 100,
        "completed_steps": 100,
        "pairs_per_instance": 4,
        "data_rows": 3_000_000,
        "data_index": "/data/index.json",
        "data_files": [{"path": "/data/0.parquet", "sha256": "d" * 64}],
        "family_sha256": "f" * 64,
        "stream_contract": "matched deterministic stream",
        "prompt_contract": "one input board only; assistant target only in loss",
        "max_length": 2048,
        "max_sequence_length_seen": 1866,
        "warmup_steps": 10,
        "seed": 42,
        "model": "/model",
        "model_learning_rate": model_lr,
        "task_learning_rate": id_lr if mode == "factorized" else None,
        "view_learning_rate": id_lr if mode == "factorized" else None,
        "initial_loss_since_resume": 1.0,
        "final_loss": loss,
        "last_20_mean_loss": loss,
        "mean_loss_since_resume": loss + 0.1,
        "examples_seen_total": 3200,
        "tokens_seen_total": 123456,
        "loss_count_total": 100,
        "augmentation_instance_count": 3_000_000 if mode == "factorized" else 0,
        "virtual_tokens": 1 if mode == "factorized" else 0,
        "elapsed_seconds_since_resume": 100.0,
        "peak_reserved_bytes": 10,
    }
    trace = {
        "start_step": 0,
        "completed_steps": 100,
        "losses_since_resume": [1.0] + [loss] * 99,
    }
    trace_path = arm / "loss_trace.json"
    trace_path.write_text(json.dumps(trace))
    payload["loss_trace_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    (arm / "result.json").write_text(json.dumps(payload))


def test_selects_matched_model_lr_and_best_id_lr(tmp_path: Path) -> None:
    for model_lr, no_id_loss in ((1e-6, 0.8), (3e-6, 0.6), (1e-5, 0.9)):
        write_result(tmp_path, "none", model_lr, 1e-4, no_id_loss)
        write_result(tmp_path, "factorized", model_lr, 3e-5, no_id_loss + 0.1)
        write_result(tmp_path, "factorized", model_lr, 1e-4, no_id_loss - 0.1)
        write_result(tmp_path, "factorized", model_lr, 3e-4, no_id_loss + 0.2)
    output = tmp_path / "analysis.json"

    subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--output", str(output)],
        check=True,
    )

    selection = json.loads(output.read_text())["selection"]
    assert selection["model_learning_rate"] == 3e-6
    assert selection["best_id_learning_rate"] == 1e-4
    result = json.loads(output.read_text())
    assert result["analyzer_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    factorized = next(
        row
        for row in result["records"]
        if row["mode"] == "factorized"
        and row["model_learning_rate"] == 3e-6
        and row["task_learning_rate"] == 1e-4
    )
    assert factorized["paired_no_id_loss_delta"]["paired_steps"] == 100
    assert factorized["paired_no_id_loss_delta"]["id_lower_loss_steps"] == 99


def test_rejects_an_incomplete_probe_matrix(tmp_path: Path) -> None:
    write_result(tmp_path, "none", 3e-6, 1e-4, 0.6)
    write_result(tmp_path, "factorized", 3e-6, 1e-4, 0.5)
    output = tmp_path / "analysis.json"

    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--output", str(output)],
            check=True,
        )

    result = json.loads(output.read_text())
    assert result["status"] == "insufficient"
    assert result["missing_probe_configs"]


def test_rejects_compute_or_stream_mismatch(tmp_path: Path) -> None:
    for model_lr, loss in ((1e-6, 0.8), (3e-6, 0.6), (1e-5, 0.9)):
        write_result(tmp_path, "none", model_lr, 1e-4, loss)
        for id_lr in (3e-5, 1e-4, 3e-4):
            write_result(tmp_path, "factorized", model_lr, id_lr, loss - 0.1)
    drifted = tmp_path / "factorized_3e-06_0.0001" / "result.json"
    payload = json.loads(drifted.read_text())
    payload["tokens_seen_total"] += 1
    drifted.write_text(json.dumps(payload))
    output = tmp_path / "analysis.json"

    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--output", str(output)],
            check=True,
        )

    result = json.loads(output.read_text())
    assert result["status"] == "insufficient"
    assert result["probe_contract_errors"] == [
        {
            "arm": "factorized_3e-06_0.0001",
            "mismatches": {"tokens_seen_total": {"actual": 123457, "expected": 123456}},
        }
    ]
