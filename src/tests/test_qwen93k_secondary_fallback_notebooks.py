from __future__ import annotations

import importlib
import json

from scripts.create_qwen93k_secondary_fallback_notebooks import (
    ARCHITECTS_OFFICIAL_SHA256,
    ARCHITECTS_OUTPUT_NOTEBOOK,
    CODET5_REFERENCE_TASK_COUNT,
    CODET5_REFERENCE_TTT_ITEMS,
    CODET5_TTT_ITEMS_PER_TASK,
    CODET5_OUTPUT_NOTEBOOK,
    GIOTTO_OUTPUT_NOTEBOOK,
    _official_architects_runner_source,
    build_notebook,
)


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))


def test_codet5_drm_notebook_contract():
    notebook = build_notebook("codet5")
    source = _source(notebook)
    assert "nvarc-qwen3-4b-step93000" in source
    assert "MODEL_CONFIG_MODULES\": \"codet5_large" in source
    assert "ENSEMBLE_CODET5_GROUP_SIZE = 4" in source
    assert "ENSEMBLE_CODET5_TTT_ITEMS_PER_TASK = 375" in source
    assert "core_group_" in source
    assert "group_fallback_targets_by_task" in source
    assert '"GROUP_SIZE": "4"' in source
    assert "write_taskwise_fallback_challenges" in source
    assert "remap_taskwise_fallback_candidates" in source
    assert '"CODET5_TTT_ITEMS": str(phase["ttt_item_budget"])' in source
    assert '"GLOBAL_TTT_SAMPLES": str(phase["ttt_item_budget"])' in source
    assert '"CODET5_GROUP_ITEMIZED_TEST_ITEMS": "true"' in source
    assert '"CODET5_DEDUPLICATE_TTT_KEYS": "true"' in source
    assert '"GLOBAL_TTT_SAMPLES": "10000"' not in source
    assert '"ttt_item_budget": codet5_ttt_items_per_task * parent_task_count' in source
    assert "original task(s) ×" in source
    assert "merge_qwen_with_fallback_candidates" in source
    assert "pre_drm_fallback_candidates.json" in source
    assert "refresh_slot_report_after_fallback" in source
    assert '"DRM_TASK_GROUP_SIZE": "1"' in source
    assert '"priority_order": ["both_missing", "missing_second", "missing_first", "invalid"]' in source
    assert "an NVARC grid remains" in source
    assert source.index("Starting Qwen 93k primary solver...") < source.index("Secondary preflight unavailable")
    assert source.index("NVARC slot summary:") < source.index("DRM code preflight failed:")
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_codet5_ttt_budget_is_parent_task_based(monkeypatch):
    assert CODET5_REFERENCE_TTT_ITEMS == 45_000
    assert CODET5_REFERENCE_TASK_COUNT == 120
    assert CODET5_TTT_ITEMS_PER_TASK == 375
    assert [CODET5_TTT_ITEMS_PER_TASK * task_count for task_count in range(1, 5)] == [
        375,
        750,
        1125,
        1500,
    ]

    monkeypatch.setenv("CODET5_TTT_ITEMS", "1500")
    monkeypatch.setenv("CODET5_GROUP_ITEMIZED_TEST_ITEMS", "true")
    monkeypatch.setenv("CODET5_DEDUPLICATE_TTT_KEYS", "true")
    from src.modules.config.model_configs import codet5_large

    module = importlib.reload(codet5_large)
    training = module.MODEL_CONFIG["training"]
    assert training["target_total_ttt_items"] == 1500
    assert training["group_itemized_test_items"] is True
    assert training["deduplicate_ttt_keys"] is True


def test_giotto_notebook_uses_best_saved_profile_and_missing_items_only():
    notebook = build_notebook("giotto")
    source = _source(notebook)
    assert "MODEL_CONFIG_MODULES\": \"giotto_longt5_submission_best" in source
    assert "recovered 18.47-point V6 Giotto profile" in source
    assert '"GIOTTO_TRAIN_BATCH_SIZE": "4"' in source
    assert '"GIOTTO_GRADIENT_ACCUMULATION_STEPS": "2"' in source
    assert '"GIOTTO_EVAL_BATCH_SIZE": "8"' in source
    assert '"GIOTTO_TRAIN_EPOCHS": "1"' in source
    assert '"GIOTTO_GENERATION_NUM_VIEWS": "40"' in source
    assert '"GIOTTO_GENERATION_BEAM_SIZE": "2"' in source
    assert '"GIOTTO_TTT_COLOR_PERMUTATIONS": "8"' in source
    assert '"GIOTTO_TTT_DEMO_REORDERS": "4"' in source
    assert '"GIOTTO_SCORING_CANDIDATE_LIMIT": "0"' in source
    assert '"GIOTTO_CANDIDATE_POOL_TOP_K": "0"' in source
    assert '"GIOTTO_MAX_SUPPORT_PAIRS": "1"' in source
    assert "phase_specs = [(\"core\", target_sets[\"core\"])]" in source
    assert "phase_specs.append((\"invalid\", target_sets[\"invalid\"]))" in source
    assert "write_itemized_fallback_challenges" in source
    assert "remap_itemized_fallback_candidates" in source
    assert "DRM-after-CodeT5" not in source
    assert "an NVARC grid remains" in source
    assert source.index("Starting Qwen 93k primary solver...") < source.index("Secondary preflight unavailable")
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_architects_2025_notebook_uses_official_llada_ttt_and_safe_item_merge():
    notebook = build_notebook("architects")
    source = _source(notebook)
    assert "official second-place" in source
    assert "lladamix1400k-l45-m20-k1-gg2m-3uof4lei-size230k-4b" in source
    assert "lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit" in source
    assert "wb55l_nemomini_fulleval" not in source
    assert 'phase_specs = [("core", target_sets["core"])]' in source
    assert "write_taskwise_fallback_challenges" in source
    assert "compact_ids=True" in source
    assert "remap_taskwise_fallback_candidates" in source
    assert "transformers==4.51.3" in source
    assert "peft==0.15.2" in source
    assert "flash_attn==2.7.4.post1" in source
    assert "ttt_steps=128" in source
    assert "gpus = 4" in source
    assert "r=64" in source
    assert "lora_alpha=16" in source
    assert "5e-5" in source
    assert "ttt_steps_per_parent=128" in source
    assert "Starting official ARChitects 2025 LLaDA fallback:" in source
    assert "ARCHITECTS_OUTPUT_PATH" in source
    assert '"-m", "venv", "--system-site-packages"' in source
    assert '[str(official_python), "-u", str(RUNNER_PATH)]' in source
    assert "timeout=bounded_setup_timeout()" in source
    assert "official_run_complete.json" in source
    assert "start_new_session=True" in source
    assert "os.killpg(process.pid, signal.SIGTERM)" in source
    assert "stage_hard_stop + 60" not in source
    assert "runner writes to an isolated candidate file" in source
    assert "DRM-after-ARChitects 2025 plan:" in source
    assert '"DRM_TASK_GROUP_SIZE": "1"' in source
    assert source.index("Starting Qwen 93k primary solver...") < source.index(
        "Starting official ARChitects 2025 LLaDA fallback:"
    )
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_official_architects_runner_is_pinned_and_keeps_2025_settings():
    assert ARCHITECTS_OFFICIAL_SHA256 == (
        "32555c8c5522c10a3cc77490936af4d239d5b0de19aa13fe4cfbc5c032ea569e"
    )
    source = _official_architects_runner_source()
    assert "This notebook contains our second place submission" in source
    assert 'size_model_path = os.environ["ARCHITECTS_SIZE_MODEL_PATH"]' in source
    assert 'base_model_path = os.environ["ARCHITECTS_BASE_MODEL_PATH"]' in source
    assert "sys.path.insert(0, run_dir)" in source
    assert "ttt_steps=128" in source
    assert "gpus = 4" in source
    assert "infer_use_persistent_workers = False" in source
    assert "r=64" in source
    assert "lora_alpha=16" in source
    assert "'lr': 5e-5" in source
    assert "num_cycles=0.4" in source
    assert "n_steps = 141" in source
    assert "steps = 51" in source
    assert "n_restarts = 2" in source
    assert "/kaggle/working/submission.json" not in source


def test_secondary_notebooks_match_builders():
    assert json.loads(CODET5_OUTPUT_NOTEBOOK.read_text()) == build_notebook("codet5")
    assert json.loads(GIOTTO_OUTPUT_NOTEBOOK.read_text()) == build_notebook("giotto")
    assert json.loads(ARCHITECTS_OUTPUT_NOTEBOOK.read_text()) == build_notebook("architects")


def test_secondary_notebook_cells_compile():
    for kind in ("codet5", "giotto", "architects"):
        for index, cell in enumerate(build_notebook(kind)["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if source.startswith("%%"):
                source = "\n".join(source.splitlines()[1:])
            compile(source, f"{kind}-fallback-cell-{index}", "exec")
