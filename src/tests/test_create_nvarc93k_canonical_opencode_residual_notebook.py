from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_canonical_opencode_residual_notebook as builder  # noqa: E402


def _text(source: object) -> str:
    return "".join(source) if isinstance(source, list) else str(source or "")


def _source(notebook: dict, index: int) -> str:
    return _text(notebook["cells"][index].get("source"))


def test_user_clone_differs_from_scored_primary_only_by_rescore_override():
    scored = json.loads(builder.CANONICAL_SOURCE_NOTEBOOK.read_text())
    clone = json.loads(builder.USER_CLONE_NOTEBOOK.read_text())
    assert len(scored["cells"]) == len(clone["cells"]) == 10

    scored_code = "\n".join(_text(cell.get("source")) for cell in scored["cells"])
    clone_code = "\n".join(_text(cell.get("source")) for cell in clone["cells"])
    assert scored_code.replace("RESCORE_AUG_PERMUTE_N = 2", "RESCORE_AUG_PERMUTE_N = 1") == clone_code
    assert scored_code.count("RESCORE_AUG_PERMUTE_N = 2") == 1
    assert clone_code.count("RESCORE_AUG_PERMUTE_N = 1") == 2


def _settings_namespace(cell_source: str) -> dict:
    magic, separator, body = cell_source.partition("\n")
    assert magic == "%%writefile settings.py"
    assert separator == "\n"
    namespace: dict = {}
    exec(compile(body, "settings.py", "exec"), namespace)
    return namespace


def test_generated_notebook_normalizes_only_settings_and_preserves_other_primary_cells():
    scored = json.loads(builder.CANONICAL_SOURCE_NOTEBOOK.read_text())
    generated = builder.build_notebook()

    assert len(generated["cells"]) == 18
    assert generated["cells"][:2] == scored["cells"][:2]
    assert "deadline_started_in_first_execution_cell" in _source(generated, 2)
    assert generated["cells"][3] != scored["cells"][2]
    for generated_index, scored_index in ((4, 3), (5, 4), (6, 5), (7, 6), (8, 7), (9, 8)):
        assert generated["cells"][generated_index] == scored["cells"][scored_index]
    assert "result.returncode" in _source(generated, 12)
    assert generated["metadata"] == scored["metadata"]
    assert generated["nbformat"] == scored["nbformat"]
    assert generated["nbformat_minor"] == scored["nbformat_minor"]


def test_normalized_settings_have_one_authoritative_assignment_and_match_scored_effective_values():
    scored = json.loads(builder.CANONICAL_SOURCE_NOTEBOOK.read_text())
    generated = builder.build_notebook()
    original_settings = _source(scored, 2)
    normalized_settings = _source(generated, 3)
    assert (
        sum(_source(generated, index).startswith("%%writefile settings.py") for index in range(len(generated["cells"])))
        == 1
    )

    original_namespace = _settings_namespace(original_settings)
    normalized_namespace = _settings_namespace(normalized_settings)
    original_constants = {key: value for key, value in original_namespace.items() if key.isupper()}
    normalized_constants = {key: value for key, value in normalized_namespace.items() if key.isupper()}
    assert normalized_constants == original_constants
    assert normalized_namespace["train_aug_count"]() == 32
    assert normalized_namespace["inference_aug_count"]() == 16
    assert normalized_namespace["rescore_aug_count"]() == 16

    assert "AUTHORITATIVE SCORED-EQUIVALENT SETTINGS" in normalized_settings
    assert normalized_settings.count("AUTHORITATIVE SCORED-EQUIVALENT SETTINGS") == 1
    for stale in (
        "MAX_SECONDS_PER_KEY = 1200",
        "TRAIN_AUG_PERMUTE_N = 16",
        "RESCORE_AUG_PERMUTE_N = 1",
        'KGMON_RESCORING_MODE = "rescore"',
    ):
        assert stale not in normalized_settings
    for name in (
        "TIMEOUT_SAFETY_SECONDS",
        "MAX_SECONDS_PER_KEY",
        "MAX_SECONDS_PER_GROUP",
        "MIN_SECONDS_TO_START_GROUP",
        "GROUP_SIZE",
        "TTT_GROUP_SIZE",
        "INFERENCE_GROUP_SIZE",
        "TRAIN_AUG_PERMUTE_N",
        "TRAIN_AUG_EXACT_COUNT",
        "TRAIN_AUG_SHUFFLE_KEYS",
        "TRAIN_AUG_SEED",
        "INFERENCE_AUG_PERMUTE_N",
        "INFERENCE_AUG_EXACT_COUNT",
        "INFERENCE_AUG_SEED",
        "INFERENCE_PROMPTS_PER_BASE_BATCH",
        "RESCORE_AUG_PERMUTE_N",
        "RESCORE_AUG_EXACT_COUNT",
        "RESCORE_AUG_SEED",
        "KGMON_RESCORING_MODE",
        "SELECTION_ALGORITHM",
    ):
        assignment = rf"^{re.escape(name)}(?:\s*:\s*[^=]+)?\s*="
        assert len(re.findall(assignment, normalized_settings, flags=re.MULTILINE)) == 1

    assert "8 * 4 = 32 training items per source puzzle" in normalized_settings
    assert "8 * 2 = 16 rescoring prompts" in normalized_settings
    assert "old TRAIN_AUG_N" not in normalized_settings
    assert "# Time / timeout" not in normalized_settings


def test_primary_keeps_full_budget_order_and_scored_rescore_setting():
    generated = builder.build_notebook()
    settings = _source(generated, 3)
    starter = _source(generated, 7)
    run_all = _source(generated, 9)

    assert "TOTAL_RUN_SECONDS = 12 * 3600" in settings
    assert "RESCORE_AUG_PERMUTE_N = 2" in settings
    assert 'KGMON_RESCORING_MODE = "both"' in settings
    assert "keys = sorted(data.keys())" in starter
    assert "visible_task_cells" not in starter
    assert 'subprocess.run([sys.executable, "starter.py"' in run_all
    assert "ENSEMBLE_OPENCODE_RESERVE_SECONDS" not in settings


def test_visible_guard_does_not_patch_hidden_primary_and_binds_hashes():
    generated = builder.build_notebook()
    early_deadline = _source(generated, 2)
    guard = _source(generated, 11)

    assert "if CFG.is_rerun():" in guard
    assert 'else:\n    Path("run_all.py").write_text' in guard
    assert builder.CANONICAL_SOURCE_SHA256 in guard
    for digest in builder.FALLBACK_SOURCE_SHA256.values():
        assert digest in guard
    for name, value in builder.SCORED_EFFECTIVE_SETTINGS.items():
        assert repr(name) in guard
        assert repr(value) in guard
    assert "resolved_primary_settings != expected_primary_settings" in guard
    assert '"resolved_primary_settings_sha256": resolved_primary_settings_sha256' in guard
    assert "now + 12 * 3600" not in guard
    assert "deadline_started_in_first_execution_cell" in early_deadline
    assert "hard_stop" in early_deadline
    assert "VISIBLE_FAST_COMPLETE" in guard


def test_fallback_is_configured_only_after_original_execution_cell():
    generated = builder.build_notebook()
    primary_execution = _source(generated, 12)
    fallback_config = _source(generated, 13)
    assert "subprocess.run" in primary_execution
    assert "starter_returncode" in primary_execution
    assert "usable_nonzero_grid_count" in primary_execution
    assert "nvarc_last_valid_primary_submission.json" in primary_execution
    assert "ENSEMBLE_OPENCODE_MIN_START_SECONDS" not in primary_execution
    assert "# These attributes are installed only after the scored-equivalent primary" in fallback_config
    assert "ENSEMBLE_OPENCODE_MIN_START_SECONDS = 70 * 60" in fallback_config
    assert "NVARC primary did not complete successfully" in fallback_config
    assert '"submission_sha256": primary_submission_sha256' in fallback_config
    assert "ENSEMBLE_OPENCODE_RESERVE_SECONDS" not in fallback_config


def test_handoff_and_runtime_are_holes_only_deadline_gated_and_fail_closed():
    generated = builder.build_notebook()
    handoff = _source(generated, 15)
    handoff_validation = _source(generated, 16)
    runtime = _source(generated, 17)

    assert "preserve_all_valid_candidates=True" in handoff
    assert "fail_safe_submission != nvarc" in handoff
    assert "Published raw NVARC fail-safe submission" in handoff
    assert "slot report does not cover the exact challenge task set" in handoff_validation
    assert "jobs do not exactly match tasks with NVARC holes" in handoff_validation
    assert "OpenCode job is not task-atomic" in handoff_validation
    assert "handoff changed the raw canonical NVARC submission" in handoff_validation
    assert "remaining_before_start < int(CFG.ENSEMBLE_OPENCODE_MIN_START_SECONDS)" in runtime
    assert "remaining_after_server_ready" in runtime
    assert "insufficient-residual-time-after-server-ready" in runtime
    assert '"remaining_after_server_ready": remaining_after_server_ready' in runtime
    assert 'fallback_skip_reason = "no-explicit-nvarc-holes"' in runtime
    assert "OpenCode residual fallback failed closed" in runtime
    assert 'globals().get("process_handles", [])' in runtime
    assert "unverified_state_processes" in runtime
    assert "_state_process_identity_matches" in runtime
    assert "host network fallback requires an explicit Kaggle offline assertion" in runtime
    assert '["isolated", "landlock", "proot"]' in runtime
    assert "handle.wait(timeout=10)" in runtime
    assert "handle.kill()" in runtime
    assert "os.kill(pid, signal.SIGKILL)" in runtime
    assert '"verified_all_exited": not remaining_pids' in runtime
    assert '"cleanup": cleanup_receipt' in runtime
    assert "final submission task IDs do not match active challenges" in runtime
    assert "submission row count invalid" in runtime
    assert "verify_retained_nvarc_slots" in runtime
    assert '"retained_nvarc_audit": retained_audit' in runtime


def test_fallback_runtime_pins_exact_runtime_manifest_and_gguf():
    runtime = _source(builder.build_notebook(), 17)
    assert builder.OPENCODE_RUNTIME_MANIFEST_SHA256 in runtime
    assert repr(builder.OPENCODE_GGUF_BYTES) in runtime
    assert builder.OPENCODE_GGUF_SHA256 in runtime
    assert "OpenCode runtime manifest hash mismatch" in runtime
    assert "OpenCode GGUF size/hash mismatch" in runtime


def test_embedded_fallback_sources_are_build_and_runtime_hash_gated():
    generated = builder.build_notebook()
    embedded = _source(generated, 14)
    assert "expected_embedded_sha256" in embedded
    assert "embedded fallback file changed while writing" in embedded
    for target, expected_source_sha in builder.FALLBACK_SOURCE_SHA256.items():
        assert target in embedded
        assert (
            hashlib.sha256(builder.fallback_builder.EMBEDDED_FILES[target].read_bytes()).hexdigest()
            == expected_source_sha
        )


def test_new_fallback_cells_do_not_embed_solution_files_or_scoring_labels():
    generated = builder.build_notebook()
    appended = "\n".join(_source(generated, index) for index in range(10, 18))
    forbidden = (
        "arc-agi-2_evaluation_holdout30_solutions",
        "arc-agi_evaluation_solutions.json",
        "DEFAULT_SOLUTIONS",
        "def score_record(",
    )
    for marker in forbidden:
        assert marker not in appended


def test_checked_in_notebook_matches_generator():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/create_nvarc93k_canonical_opencode_residual_notebook.py")],
        check=True,
    )
    checked_in = json.loads(builder.OUTPUT_NOTEBOOK.read_text())
    assert checked_in == builder.build_notebook()
