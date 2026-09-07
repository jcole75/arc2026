from __future__ import annotations

import ast
import json
import os

from scripts.create_qwen93k_drm_ensemble_notebook import OUTPUT_NOTEBOOK, build_notebook


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))


def test_qwen93k_drm_notebook_contract():
    notebook = build_notebook()
    source = _source(notebook)

    assert "nvarc-qwen3-4b-step93000" in source
    assert "TRAIN_AUG_PERMUTE_N = 4" in source
    assert "INFERENCE_AUG_PERMUTE_N = 2" in source
    assert "lora_alpha=128" in source
    assert '"embed_tokens"' not in source.split("target_modules")[1].split("]", 1)[0]
    assert 'KGMON_RESCORING_MODE = "both"' in source
    assert 'SELECTION_ALGORITHM = "score_kgmon"' in source
    assert "ENSEMBLE_DRM_RESERVE_SECONDS" in source
    assert "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2 = 1" in source
    assert "ENSEMBLE_DRM_GROUP_SIZE = 1" in source
    assert "ENSEMBLE_DRM_TTT_MAX_STEPS = 1750" in source
    assert "ENSEMBLE_DRM_TTT_EPOCHS_PER_PARENT = 3500" in source
    assert "ENSEMBLE_DRM_TTT_BATCH_SIZE = 12" in source
    assert "ENSEMBLE_DRM_AIRV = 8" in source
    assert "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval" in source
    assert "arc2026-drm-w1280-step1600k" in source
    assert "arc2026-drm-w1280-code-20260817" in source
    assert "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM" in source
    assert "merge_qwen_with_fallback_candidates" in source
    assert "def as_arc_grid" in source
    assert "No primary grid is removed before a distinct valid replacement" in source
    assert "prioritize_fallback_items" in source
    assert '"priority_order": ["both_missing", "missing_second", "missing_first", "invalid"]' in source
    assert 'DRM_NUM_GPUS"] = "auto"' in source
    assert 'DRM_TASK_GROUP_SIZE"] = str(group_size)' in source
    assert 'DRM_TTT_SAMPLING_MODE"] = "materialized_epochs"' in source
    assert 'DRM_TTT_BUDGET_MODE"] = "per-cohort"' in source
    assert 'DRM_TTT_AUGMENTATION_POOL_PER_PARENT"] = "0"' in source
    assert 'DRM_TTT_EMA_RATE"] = "0.999"' in source
    assert 'DRM_TTT_DETERMINISTIC"] = "true"' in source
    assert "optimizer=adam_atan2 lr=6e-5" in source
    assert "limit_fallback_items" in source
    assert "write_itemized_fallback_challenges" in source
    assert "remap_itemized_fallback_candidates" in source
    assert "DRM code preflight failed:" in source
    assert source.index("Starting Qwen 93k primary solver...") < source.index("DRM code preflight failed:")
    assert source.index("Saved Qwen backup:") < source.index("DRM code preflight failed:")
    assert 'return bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))' not in source
    assert '{"1", "true", "t", "yes", "y", "on"}' in source
    assert 'os.replace(tmp_path, CFG.SUBMISSION_PATH)' in source
    assert "_find_drm_root" in source
    assert "DRM code not found under" in source
    assert "DRM_AIRV_TASK_IDS" in source
    assert "cohort_commit" in source
    assert "Published progressive ensemble:" in source
    assert "combine_fallback_candidate_maps" in source
    assert "final_notebook_cell" in source
    assert '"wandb"' not in source.split("module_requirements")[1].split("}", 1)[0]
    assert "EVAL_ONLY_KEYS" in source
    assert "Installing missing DRM dependency" in source
    assert "Keeping preinstalled" in source
    assert "not upgrading" in source
    assert 'WANDB_MODE"] = "disabled"' in source or "WANDB_MODE" in source
    assert "DRM failed; keeping the latest progressive submission." in source
    assert "arc2026-drm-wheelhouse-cp311" in source
    assert "NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE" in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_generated_qwen93k_drm_notebook_matches_builder():
    assert OUTPUT_NOTEBOOK.exists()
    on_disk = json.loads(OUTPUT_NOTEBOOK.read_text())
    assert on_disk == build_notebook()


def test_qwen93k_drm_notebook_code_cells_compile():
    notebook = build_notebook()
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = "".join(cell.get("source", []))
        if text.startswith("%%"):
            text = "\n".join(text.splitlines()[1:])
        compile(text, f"ensemble-cell-{index}", "exec")


def test_qwen93k_rerun_detector_parses_false_and_true_values(monkeypatch):
    notebook = build_notebook()
    settings_source = "".join(notebook["cells"][2]["source"])
    settings_source = "\n".join(settings_source.splitlines()[1:])
    tree = ast.parse(settings_source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "is_rerun"
    )
    namespace = {"os": os}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "is-rerun", "exec"), namespace)

    for value in (None, "", "0", "false", "False", "no", "off"):
        if value is None:
            monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
        else:
            monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", value)
        assert namespace["is_rerun"]() is False
    for value in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", value)
        assert namespace["is_rerun"]() is True
