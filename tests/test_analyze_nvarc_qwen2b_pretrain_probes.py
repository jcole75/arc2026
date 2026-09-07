from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_nvarc_qwen2b_pretrain_probes.py"


def write_result(root: Path, mode: str, batch: int, reserved_mib: int) -> None:
    arm = root / f"{mode}_b{batch}"
    arm.mkdir()
    result = {
        "status": "complete",
        "mode": mode,
        "batch_size": batch,
        "examples_seen_total": batch * 3,
        "tokens_seen_since_resume": batch * 30,
        "elapsed_seconds_since_resume": 3.0,
        "peak_allocated_bytes": reserved_mib * 2**20,
        "peak_reserved_bytes": reserved_mib * 2**20,
        "initial_loss_since_resume": 1.0,
        "final_loss": 0.5,
        "last_20_mean_loss": 0.7,
        "fixed_row_indices": [124987, 1001572, 2000714],
        "pairs_per_instance": 4,
        "max_sequence_length_seen": 1864,
    }
    (arm / "result.json").write_text(json.dumps(result))


def test_selects_largest_common_batch_below_memory_limit(tmp_path: Path) -> None:
    for mode in ("none", "factorized"):
        write_result(tmp_path, mode, 8, 40)
        write_result(tmp_path, mode, 16, 90)
    output = tmp_path / "analysis.json"

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "--output",
            str(output),
            "--gpu-total-mib",
            "100",
            "--max-memory-fraction",
            "0.85",
        ],
        check=True,
    )

    result = json.loads(output.read_text())
    assert result["safe_common_batches"] == [8]
    assert result["selected_batch_size"] == 8


def test_rejects_successful_probe_that_did_not_cover_long_rows(tmp_path: Path) -> None:
    for mode in ("none", "factorized"):
        write_result(tmp_path, mode, 8, 40)
    bad = tmp_path / "factorized_b8" / "result.json"
    payload = json.loads(bad.read_text())
    payload["max_sequence_length_seen"] = 512
    bad.write_text(json.dumps(payload))
    output = tmp_path / "analysis.json"

    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--root",
                str(tmp_path),
                "--output",
                str(output),
                "--gpu-total-mib",
                "100",
            ],
            check=True,
        )

    result = json.loads(output.read_text())
    assert result["status"] == "invalid_probe_contract"
    assert result["probe_contract_errors"][0]["errors"] == ["max_sequence_length_seen"]
