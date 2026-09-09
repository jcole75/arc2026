from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_nvarc_uno_grid_benchmark import (
    EXPECTED_ITEMS,
    EXPECTED_MAX_MODEL_LEN,
    EXPECTED_MAX_NEW_TOKENS,
    EXPECTED_OUTPUT_LENGTH,
    EXPECTED_PROMPT_LENGTH,
    EXPECTED_SEED,
    MATRIX,
    build_child_command,
    case_name,
    validate_plan_and_prompts,
    validate_smoke_admission,
)


def _frozen_fixture(tmp_path: Path) -> tuple[Path, Path]:
    prompts = [
        {
            "id": f"synthetic-copy-{index:02d}",
            "prompt_ids": [index % 16] * EXPECTED_PROMPT_LENGTH,
            "expected_copy_ids": [index % 16] * EXPECTED_OUTPUT_LENGTH,
            "prompt_length": EXPECTED_PROMPT_LENGTH,
        }
        for index in range(EXPECTED_ITEMS)
    ]
    prompts_path = tmp_path / "PROMPTS.json"
    prompts_path.write_text(json.dumps(prompts, separators=(",", ":")))
    import hashlib

    prompt_sha256 = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    plan = {
        "status": "prepared_not_launched",
        "scope": "Synthetic grid-generation throughput only; no ARC score",
        "model": "NVARC Qwen3-4B step93000",
        "adapter": "/media/jcole75/8T/adapter",
        "prompt_sha256": prompt_sha256,
        "items": EXPECTED_ITEMS,
        "prompt_lengths": [EXPECTED_PROMPT_LENGTH],
        "expected_output_length": EXPECTED_OUTPUT_LENGTH,
        "max_new_tokens": EXPECTED_MAX_NEW_TOKENS,
        "max_model_len": EXPECTED_MAX_MODEL_LEN,
        "seed": EXPECTED_SEED,
        "matrix": [dict(item) for item in MATRIX],
    }
    plan_path = tmp_path / "PLAN.json"
    plan_path.write_text(json.dumps(plan))
    return plan_path, prompts_path


def test_frozen_plan_prompt_validation_is_deterministic(tmp_path: Path) -> None:
    plan_path, prompts_path = _frozen_fixture(tmp_path)
    plan, prompts, metadata = validate_plan_and_prompts(plan_path, prompts_path)
    assert plan["status"] == "prepared_not_launched"
    assert len(prompts) == EXPECTED_ITEMS
    assert metadata["prompts_sha256"] == plan["prompt_sha256"]
    assert metadata["cases"] == [dict(item) for item in MATRIX]
    assert metadata["prompt_ids"][0] == "synthetic-copy-00"


def test_plan_validation_rejects_prompt_length_drift(tmp_path: Path) -> None:
    plan_path, prompts_path = _frozen_fixture(tmp_path)
    prompts = json.loads(prompts_path.read_text())
    prompts[0]["prompt_ids"] = prompts[0]["prompt_ids"][:-1]
    prompts_path.write_text(json.dumps(prompts))
    plan = json.loads(plan_path.read_text())
    import hashlib

    plan["prompt_sha256"] = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(Exception, match="does not contain 383 compact ids"):
        validate_plan_and_prompts(plan_path, prompts_path)


def test_smoke_admission_requires_two_exact_completed_arms(tmp_path: Path) -> None:
    status = {
        "status": "complete",
        "adapter_engine_load_verified": True,
        "exact_match": [True, True],
    }
    (tmp_path / "STATUS.json").write_text(json.dumps(status))
    for arm in ("ar", "uno"):
        (tmp_path / f"{arm}.json").write_text(
            json.dumps({"status": "complete", "normalized_token_ids": [[1], [2]]})
        )
    admission = validate_smoke_admission(tmp_path)
    assert admission["status"]["exact_match"] == [True, True]
    assert set(admission["arms"]) == {"ar", "uno"}

    status["exact_match"] = [True, False]
    (tmp_path / "STATUS.json").write_text(json.dumps(status))
    with pytest.raises(Exception, match="not exact 2/2"):
        validate_smoke_admission(tmp_path)


def test_child_command_freezes_case_runtime_inputs(tmp_path: Path) -> None:
    case = dict(MATRIX[3])
    command = build_child_command(
        runtime_python=Path("/home/jcole75/arc2026/work/runtime/pinned/bin/python"),
        script=Path("/home/jcole75/arc2026/scripts/run_nvarc_uno_grid_benchmark.py"),
        plan_path=tmp_path / "PLAN.json",
        prompts_path=tmp_path / "PROMPTS.json",
        source=Path("/media/jcole75/8T/source"),
        model=Path("/media/jcole75/8T/model"),
        adapter=Path("/media/jcole75/8T/adapter"),
        stage=tmp_path / case_name(case),
        case=case,
    )
    assert command[0].endswith("/bin/python")
    assert "--child" in command
    assert command[command.index("--case") + 1] == "uno_c15"
    assert command[command.index("--concurrency") + 1] == "15"
    assert command[command.index("--block-size") + 1] == "4"
