"""C26 CPU contracts: frozen NVARC cells, vLLM fast-load serving settings, follow-up gate, visible-skip cell."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as builder
import notebook_flashnext_sglang as c25b
import notebook_flashnext_vllm as c26b
import c26_flashnext_vllm_runtime as runtime


@pytest.fixture(scope="module")
def built():
    return builder.build_notebook(builder.Options(llm="flashnext-vllm", llm_streams=16, max_context=98304,
                                                  kv_dtype="bf16", followup_gate=True, visible_skip=True))


def test_frozen_nvarc_cells_and_layout(built):
    nb, report = built
    ref = json.loads(c25b.REFERENCE.read_text())
    for index in c25b.NVARC_CELLS:
        assert nb["cells"].count(ref["cells"][index]) == 1
    assert builder.source(nb["cells"][2]) == c26b.SKIP_CELL
    assert builder.source(nb["cells"][3]) == c25b.EARLY_FALLBACK
    assert builder.source(nb["cells"][-1]) == c26b.FINAL_CELL
    assert "c26_flashnext_vllm_runtime import run" in c26b.FINAL_CELL
    assert len(report["added_cells"]) == 2 + len(c26b.MODULES) + 1


def test_settings_and_inline_client(built):
    nb, report = built
    cfg = builder.literal(nb, "SETTINGS")
    runtime.validate_settings(cfg)
    assert cfg["llm"] == "flashnext-vllm" and cfg["served_model_name"] == "fnx" and cfg["server_port"] == 8043
    assert cfg["direct_max_tokens"] == 65536 and cfg["llm_streams"] == 16 and cfg["indexer_kv_dtype"] == "bf16"
    assert cfg["direct_followup_gate"] is True and cfg["visible_skip_cell"] is True
    assert cfg["kv_cache_dtype"] == "auto" and cfg["moe_backend"] == "humming" and cfg["dense_bits"] == "INT8"
    assert cfg["ssm_state_dtype"] == "float32"  # the tested accurate config; Ronen's 10-21 canary ran bf16 by accident
    assert cfg["direct_slot_policy"] == "direct_first"
    _, inline = builder.inline_files(nb)
    assert b"--nvarc-submission" in inline["scripts/direct_arm.py"]
    assert b"followup_skipped" in inline["scripts/direct_arm.py"]
    for name in c26b.MODULES:
        assert ("scripts/" + name) in inline
    meta = report["kernel_metadata"]
    assert meta["dataset_sources"] == [c26b.BUNDLE, c26b.OVERLAY, c26b.HYBRID]
    assert c26b.VENV_KERNEL in meta["kernel_sources"]
    assert meta["enable_internet"] is False


def test_runtime_patches_c25_and_builds_gated_client():
    import c25_flashnext_runtime as c25
    import c24_sglang_canary as c24
    assert c25.validate_settings is runtime._validate_dispatch
    assert c25.client_command is runtime._client_dispatch
    assert c24.metrics is runtime._metrics_dispatch
    # C25 (SGLang) settings still validate through the original C25 rules
    with pytest.raises(ValueError):
        c25.validate_settings({"llm": "flashnext-sglang", "llm_streams": 0})
    cfg = dict(llm="flashnext-vllm", llm_streams=16, max_context=98304, direct_reasoning_effort="xhigh", direct_max_tokens=65536,
               server_port=8043, served_model_name="fnx", direct_launch_reserve_seconds=1500,
               direct_stream_tokens_per_second=0.0, direct_min_useful_tokens=49152, direct_followup_gate=True,
               direct_visible_reasoning_effort="low", direct_visible_max_tokens=24576)
    argv = c25.client_command("py", Path("/b"), Path("/p"), Path("/d"), cfg, True, 0, 40000)
    assert argv[-2:] == ["--nvarc-submission", "/kaggle/working/nvarc_submission.json"]
    assert "--resume" in argv and "--chain-tests" in argv and "--second-guess" in argv
    cfg["direct_followup_gate"] = False
    assert "--nvarc-submission" not in runtime.client_command("py", Path("/b"), Path("/p"), Path("/d"), cfg, True, 0, 40000)


def test_validate_rejects_drift():
    good = dict(llm="flashnext-vllm", llm_streams=16, max_context=98304, batched_tokens=8192, indexer_kv_dtype="bf16",
                gpu_memory_utilization=0.96, server_startup_seconds=3000, direct_max_tokens=65536,
                token_stall_minutes=10, poll_seconds=5, gpu_release_timeout_seconds=60, direct_attempts=1,
                direct_reasoning_effort="xhigh", direct_second_guess=True, direct_chain_tests=True,
                direct_slot_policy="direct_first", direct_followup_gate=True, served_model_name="fnx", server_port=8043,
                kv_cache_dtype="auto", moe_backend="humming")
    runtime.validate_settings(good)
    for key, bad in (("max_context", 70000), ("indexer_kv_dtype", "int8"), ("server_port", 8025),
                     ("kv_cache_dtype", "fp8"), ("moe_backend", "triton"),
                     ("direct_slot_policy", "nvarc_first"), ("direct_followup_gate", 1), ("llm", "flashnext-sglang")):
        with pytest.raises(ValueError):
            runtime.validate_settings({**good, key: bad})


def test_options_policy():
    with pytest.raises(ValueError):
        builder.Options(llm="flashnext-vllm", kv_dtype="fp8_e4m3").validate()
    with pytest.raises(ValueError):
        builder.Options(llm="flashnext-vllm", kv_dtype="bf16", no_nvarc=True).validate()
    builder.Options(llm="flashnext-vllm", kv_dtype="bf16", followup_gate=True, visible_skip=True).validate()
