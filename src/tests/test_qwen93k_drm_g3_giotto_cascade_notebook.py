from __future__ import annotations

import json

from scripts.create_qwen93k_drm_g3_giotto_cascade_notebook import (
    OUTPUT_NOTEBOOK,
    build_notebook,
)


def _source(notebook: dict) -> str:
    return "\n".join(
        "".join(cell.get("source", [])) for cell in notebook.get("cells", [])
    )


def test_cascade_notebook_contract():
    notebook = build_notebook()
    source = _source(notebook)

    assert "nvarc-qwen3-4b-step93000" in source
    assert "historical_scored_source_notebook_sha256" in source
    assert '"DRM_TASK_GROUP_SIZE": "3"' in source
    assert '"DRM_TTT_MAX_STEPS": "1750"' in source
    assert '"DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500"' in source
    assert '"DRM_TTT_BATCH_SIZE": "12"' in source
    assert '"DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8"' in source
    assert '"DRM_EVAL_BATCH_SIZE": "32"' in source
    assert "optimizer=adam_atan2 lr=6e-5" in source
    assert "lr_min_ratio=0.1 +lr_schedule=cosine" in source
    assert '"DRM_TTT_EMA_RATE": "0.999"' in source
    assert '"DRM_TTT_DETERMINISTIC": "true"' in source
    assert "write_taskwise_fallback_challenges" in source
    assert "remap_taskwise_fallback_candidates" in source
    assert '("top2_holes", ("both_missing", "missing_second"))' in source
    assert '"priority_order": [name for name, _queue_names in phase_specs]' in source
    assert "cohort_commit" in source
    assert "drm_fallback_candidates.json" in source
    assert '"drm_runner_buffer_seconds": 120' in source
    assert '"overall_final_buffer_seconds": 600' in source
    assert 'targets = prioritize_fallback_items(slot_report)["both_missing"]' in source
    assert '"GIOTTO_GENERATION_NUM_VIEWS": "40"' in source
    assert '"GIOTTO_GENERATION_BEAM_SIZE": "2"' in source
    assert '"GIOTTO_TTT_COLOR_PERMUTATIONS": "8"' in source
    assert '"GIOTTO_TTT_DEMO_REORDERS": "4"' in source
    assert '"GIOTTO_RETURN_TOP_K": "2"' in source
    assert "merge_qwen_drm_giotto" in source
    assert "attempt_2_only_for_original_qwen_both_missing" in source
    assert "VISIBLE_FAST_COMPLETE: Qwen, DRM, and Giotto were not started" in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_cascade_stage_order_and_deadlines():
    source = _source(build_notebook())

    qwen = source.index("Qwen stage deadline:")
    drm = source.index("Starting DRM priority phase:")
    giotto = source.index("Starting Giotto for original Qwen-unanswered items:")
    assert qwen < drm < giotto
    assert "qwen_stage_hard_stop = float(cascade_clock[\"hard_stop\"]) - 11700" in source
    assert "drm_hard_stop = overall_hard_stop - 5400" in source
    assert "stage_hard_stop = float(clock[\"hard_stop\"]) - 600" in source
    eligibility = source.split("cascade_eligible = bool(", 1)[1].split(
        "restored_last_valid", 1
    )[0]
    assert "usable_nonzero_grid_count" not in eligibility


def test_generated_cascade_notebook_matches_builder():
    assert OUTPUT_NOTEBOOK.exists()
    assert json.loads(OUTPUT_NOTEBOOK.read_text()) == build_notebook()


def test_cascade_notebook_code_cells_compile():
    for index, cell in enumerate(build_notebook()["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if source.startswith("%%"):
            source = "\n".join(source.splitlines()[1:])
        compile(source, f"cascade-cell-{index}", "exec")
