from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import ModuleType


def load_module() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts/create_nvarc_llada_missing_only_notebook.py"
    spec = importlib.util.spec_from_file_location("create_nvarc_llada_missing_only", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def source(cell: dict) -> str:
    return "".join(cell.get("source") or [])


def test_builds_ordered_primary_then_missing_only_llada_notebook() -> None:
    notebook = MODULE.build_notebook(
        checkpoint=24,
        reserve_seconds=3600,
        inference_batch_size=2,
    )
    cells = notebook["cells"]
    texts = [source(cell) for cell in cells]
    settings = next(value for value in texts if value.startswith("%%writefile settings.py"))
    coordinator_index = next(
        index
        for index, value in enumerate(texts)
        if value.startswith("%%writefile run_architects_llada_kaggle_parallel.py")
    )
    primary_index = next(index for index, value in enumerate(texts) if "run_all.py return code" in value)
    llada_index = next(index for index, value in enumerate(texts) if "LLaDA coordinator return code" in value)

    assert "ENSEMBLE_LLADA_RESERVE_SECONDS = 3600" in settings
    assert coordinator_index < primary_index < llada_index
    assert '"--checkpoint", 24' in texts[llada_index]
    assert '"--submission-path", str(SCORED_SUBMISSION)' in texts[llada_index]
    assert '"--eligible-slots", str(ELIGIBLE)' in texts[llada_index]
    assert "start_new_session=True" in texts[llada_index]
    assert "os.killpg(process.pid, signal.SIGTERM)" in texts[llada_index]
    assert "os.killpg(process.pid, signal.SIGKILL)" in texts[llada_index]
    assert 'PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True' in texts[llada_index]
    assert notebook["metadata"]["nvarc_llada_missing_only"]["inference_batch_size"] == 2
    ast.parse(texts[llada_index])


def test_production_plan_is_label_safe_and_ends_at_selected_checkpoint() -> None:
    plan = MODULE.production_plan(32, 1)
    assert plan["ttt"]["steps"] == 32
    assert plan["ttt"]["evaluation_checkpoints"] == [0, 16, 24, 32]
    assert plan["ttt"]["early_stop_on_zero_shot_agreement"] is True
    assert plan["inference"]["batch_size"] == 1
    assert plan["interpretation"]["live_training_uses_query_labels"] is False
    assert plan["interpretation"]["live_generation_uses_query_labels"] is False
    assert plan["label_safety"]["generator_solution_argument_supported"] is False
    assert "not a correctness gate" in plan["promotion"]["agreement_early_stop_role"]


def test_zero_step_plan_runs_inference_without_per_task_training() -> None:
    assert MODULE.DATASET_REF.endswith("seed20260901-step8-earlystop")
    assert MODULE.PACKAGE_DIR.endswith("seed20260901-step8-earlystop")
    assert MODULE.ADAPTER_SHA == (
        "aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a"
    )
    plan = MODULE.production_plan(0, 2, "fixed-second-llada2")
    assert plan["ttt"]["steps"] == 0
    assert plan["ttt"]["evaluation_checkpoints"] == [0]
    assert plan["ttt"]["seed"] == 20260831
    assert plan["inference"]["batch_size"] == 2
    assert plan["initial_adapter"]["source_step"] == 8
    assert plan["initial_adapter"]["adapter_model_sha256"] == (
        "aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a"
    )
    assert "seed20260901_step8" in plan["run_id"]
    assert "step16" not in plan["run_id"]


def test_fixed_second_policy_preserves_primary_first_attempt_and_omits_slot_filter() -> None:
    notebook = MODULE.build_notebook(
        checkpoint=16,
        reserve_seconds=1800,
        inference_batch_size=2,
        merge_policy="fixed-second",
    )
    texts = [source(cell) for cell in notebook["cells"]]
    phase = next(value for value in texts if "LLaDA coordinator return code" in value)
    metadata = notebook["metadata"]["nvarc_llada_missing_only"]

    assert "MERGE_POLICY = 'fixed-second'" in phase
    assert "eligibility_args = []" in phase
    assert '"attempt_2" if MERGE_POLICY == "fixed-second-llada2" else "attempt_1"' in phase
    assert 'if MERGE_POLICY in {"hard-missing", "occurrence-second-llada2"}' in phase
    assert '"--primary-submission", str(PRIMARY), *eligibility_args' in phase
    assert metadata["merge_policy"] == "fixed-second"
    assert "first candidate supplies submission attempt 2" in texts[0]
    ast.parse(phase)

    plan = MODULE.production_plan(16, 2, "fixed-second")
    assert plan["interpretation"]["fixed_deployment_policy"] == (
        "preserve NVARC attempt 1; use LLaDA attempt 1 as attempt 2"
    )


def test_fixed_second_llada2_policy_is_frozen_in_notebook_and_plan() -> None:
    notebook = MODULE.build_notebook(
        checkpoint=16,
        reserve_seconds=1800,
        inference_batch_size=2,
        merge_policy="fixed-second-llada2",
    )
    texts = [source(cell) for cell in notebook["cells"]]
    phase = next(value for value in texts if "LLaDA coordinator return code" in value)
    metadata = notebook["metadata"]["nvarc_llada_missing_only"]

    assert "MERGE_POLICY = 'fixed-second-llada2'" in phase
    assert '"--fixed-second-llada-attempt"' in phase
    assert metadata["merge_policy"] == "fixed-second-llada2"
    assert "second candidate" in texts[0]
    ast.parse(phase)

    plan = MODULE.production_plan(16, 2, "fixed-second-llada2")
    assert plan["interpretation"]["fixed_deployment_policy"] == (
        "preserve NVARC attempt 1; use LLaDA attempt 2 as attempt 2"
    )
