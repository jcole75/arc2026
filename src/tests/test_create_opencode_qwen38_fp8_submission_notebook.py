from __future__ import annotations

import json
from pathlib import Path
import re
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import create_opencode_qwen38_fp8_submission_notebook as builder


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else value


def test_tp2x2_production_contract() -> None:
    notebook = builder.build_notebook("tp2x2")
    settings = _source(notebook, 1)
    runtime = _source(notebook, 4)
    assert "TOTAL_RUN_SECONDS = 12 * 3600" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_COUNT = 2" in settings
    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 6" in settings
    assert "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536" in settings
    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"' in settings
    assert 'ENSEMBLE_OPENCODE_AIRV_MODE = "single"' in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True" in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1800" in settings
    assert 'ENSEMBLE_OPENCODE_VARIANT = "medium"' in settings
    assert 'ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT = "medium"' in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = True" in settings
    assert 'command.append("--single-code-only")' in runtime
    assert 'command.append("--code-only-phase2-prompt")' in runtime
    assert "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS = False" in settings
    assert "arc-agi-2_evaluation_holdout30_challenges.json" not in settings
    assert 'server_specs = (("0,1", 8085), ("2,3", 8086))' in runtime
    assert '"--max-model-len", "65536"' in runtime
    assert '"--kv-cache-memory", "3489660928"' in runtime
    assert '"--kv-cache-dtype", "fp8_e4m3"' in runtime
    assert '"--max-num-seqs", "3"' in runtime
    assert '"--max-num-batched-tokens", "8192"' in runtime
    assert '"--disable-custom-all-reduce"' in runtime
    assert '"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"' in runtime
    assert '"--gpu-memory-utilization", "0.95"' not in runtime
    assert "opencode_visible_throughput.json" in runtime


def test_tp2x2_terminal_cap_envelopes() -> None:
    for output_limit, precommit_limit in sorted(builder.SUPPORTED_TP2X2_CAPS):
        notebook = builder.build_notebook(
            "tp2x2",
            output_limit=output_limit,
            precommit_output_limit=precommit_limit,
        )
        settings = _source(notebook, 1)
        assert f"ENSEMBLE_OPENCODE_OUTPUT_LIMIT = {output_limit}" in settings
        assert (
            f"ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = {precommit_limit}"
            in settings
        )


def test_tp2x2_bounded8k_code32k_selection() -> None:
    notebook = builder.build_notebook(
        "tp2x2", output_limit=32768, precommit_output_limit=16384
    )
    settings = _source(notebook, 1)
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 16384" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True" in settings


def test_tp2x2_l4_medium_tool_first_selection() -> None:
    notebook = builder.build_notebook(
        "tp2x2", output_limit=12288, precommit_output_limit=1
    )
    settings = _source(notebook, 1)
    assert "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768" in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1" in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1800" in settings
    assert 'ENSEMBLE_OPENCODE_VARIANT = "medium"' in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = True" in settings


def test_tp2x2_c8_changes_only_the_scheduler_contract() -> None:
    c6 = builder.build_notebook("tp2x2")
    c8 = builder.build_notebook(
        "tp2x2",
        tp2x2_worker_concurrency=8,
        tp2x2_max_num_seqs=4,
    )
    c6_settings = _source(c6, 1)
    c8_settings = _source(c8, 1)
    c6_runtime = _source(c6, 4)
    c8_runtime = _source(c8, 4)

    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 6" in c6_settings
    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 8" in c8_settings
    assert '"--max-num-seqs", "3"' in c6_runtime
    assert '"--max-num-seqs", "4"' in c8_runtime

    assert c6_settings.replace(
        "ENSEMBLE_OPENCODE_CONCURRENCY = 6",
        "ENSEMBLE_OPENCODE_CONCURRENCY = 8",
    ) == c8_settings
    assert c6_runtime.replace(
        '"--max-num-seqs", "3"',
        '"--max-num-seqs", "4"',
    ) == c8_runtime


def test_tp2x2_rejects_unmatched_worker_slot_pairs() -> None:
    try:
        builder.build_notebook(
            "tp2x2",
            tp2x2_worker_concurrency=8,
            tp2x2_max_num_seqs=3,
        )
    except ValueError as exc:
        assert "unsupported TP2x2 worker/slot pair" in str(exc)
    else:
        raise AssertionError("unmatched TP2x2 worker/slot pair was accepted")


def test_checked_in_tp2x2_c8_matches_the_controlled_builder() -> None:
    notebook_path = (
        Path(__file__).resolve().parents[2]
        / "notebooks"
        / "arc2026-opencode-qwen38-fp8-tp2x2-65k-c8-fp8kv-production-kaggle.ipynb"
    )
    assert json.loads(notebook_path.read_text(encoding="utf-8")) == builder.build_notebook(
        "tp2x2",
        tp2x2_worker_concurrency=8,
        tp2x2_max_num_seqs=4,
    )


def test_tp2x2_c8_bounded8_changes_only_the_visible_smoke_panel() -> None:
    full = builder.build_notebook(
        "tp2x2",
        tp2x2_worker_concurrency=8,
        tp2x2_max_num_seqs=4,
    )
    bounded = builder.build_notebook(
        "tp2x2",
        tp2x2_worker_concurrency=8,
        tp2x2_max_num_seqs=4,
        visible_task_limit=8,
    )
    full_settings = _source(full, 1)
    bounded_settings = _source(bounded, 1)
    full_block = re.search(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        full_settings,
        re.DOTALL,
    )
    bounded_block = re.search(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        bounded_settings,
        re.DOTALL,
    )
    assert full_block is not None
    assert bounded_block is not None
    assert bounded_block.group(0).count('"') == 16
    assert (
        full_settings.replace(full_block.group(0), bounded_block.group(0))
        == bounded_settings
    )


def test_tp2x2_bounded8k_code30k_selection() -> None:
    notebook = builder.build_notebook(
        "tp2x2", output_limit=30000, precommit_output_limit=16384
    )
    settings = _source(notebook, 1)
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 30000" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 16384" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True" in settings


def test_tp2x2_rejects_unselected_cap_pair() -> None:
    try:
        builder.build_notebook(
            "tp2x2", output_limit=30720, precommit_output_limit=30720
        )
    except ValueError as exc:
        assert "unsupported TP2x2" in str(exc)
    else:
        raise AssertionError("unsupported cap pair was accepted")


def test_tp4_production_contract() -> None:
    notebook = builder.build_notebook("tp4")
    settings = _source(notebook, 1)
    runtime = _source(notebook, 4)
    assert "TOTAL_RUN_SECONDS = 12 * 3600" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_COUNT = 1" in settings
    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 4" in settings
    assert "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536" in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = False" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = False" in settings
    assert '"--tensor-parallel-size", "4"' in runtime
    assert '"--max-model-len", "65536"' in runtime
    assert "opencode_visible_throughput.json" in runtime
