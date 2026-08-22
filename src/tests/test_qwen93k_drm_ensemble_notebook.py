from __future__ import annotations

import json

from scripts.create_qwen93k_drm_ensemble_notebook import OUTPUT_NOTEBOOK, build_notebook


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))


def test_qwen93k_drm_notebook_contract():
    notebook = build_notebook()
    source = _source(notebook)

    assert "nvarc-qwen3-4b-step93000" in source
    assert "TRAIN_AUG_PERMUTE_N = 4" in source
    assert "INFERENCE_AUG_PERMUTE_N = 2" in source
    assert 'lora_alpha=128' in source
    assert '"embed_tokens"' not in source.split("target_modules")[1].split("]", 1)[0]
    assert 'KGMON_RESCORING_MODE = "both"' in source
    assert 'SELECTION_ALGORITHM = "score_kgmon"' in source
    assert "ENSEMBLE_DRM_RESERVE_SECONDS" in source
    assert "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2 = 2" in source
    assert "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval" in source
    assert "arc2026-drm-w1280-step1600k" in source
    assert "arc2026-drm-w1280-code-20260817" in source
    assert "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM" in source
    assert '"128"' in source
    assert "merge_qwen_with_drm" in source
    assert "def as_arc_grid" in source
    assert "treats a Qwen copy of the query input as empty" in source
    assert "remaining_task_ids" in source
    assert "limit_task_ids" in source
    assert "select_drm_adaptation_ids" in source
    assert "plan_hidden_drm_tasks" in source
    assert "DRM code preflight failed:" in source
    assert source.index("DRM code preflight failed:") < source.index("Starting Qwen 93k primary solver...")
    assert "_find_drm_root" in source
    assert "DRM code not found under" in source
    assert "Hidden rerun: DRM TTT leftovers only;" in source
    assert "DRM_AIRV_TASK_IDS" in source
    assert 'DRM_TASK_GROUP_SIZE"] = str(hidden_plan["group_size"])' in source
    assert 'DRM_MAX_GROUP_SIZE"] = str(hidden_plan["group_size"])' in source
    assert "ENSEMBLE_HIDDEN_TTT_TASKS_PER_GPU" in source
    assert "ENSEMBLE_HIDDEN_TTT_PREFERRED_GROUP = 25" in source
    assert "leftover-plus-pad" not in source
    assert "Interactive DRM adapts on the full EVAL_ONLY group:" in source
    assert "DRM interactive group TTT budget:" in source
    assert '"wandb"' not in source.split("module_requirements")[1].split("}", 1)[0]
    assert "ENSEMBLE_INTERACTIVE_TTT_REFERENCE_GROUP" in source
    assert "EVAL_ONLY_KEYS" in source
    assert "Installing missing DRM dependency" in source
    assert "Keeping preinstalled" in source
    assert "not upgrading" in source
    assert 'WANDB_MODE"] = "disabled"' in source or "WANDB_MODE" in source
    assert "DRM failed; keeping the Qwen submission." in source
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
