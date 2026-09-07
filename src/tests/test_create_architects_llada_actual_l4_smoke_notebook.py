from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts/create_architects_llada_actual_l4_smoke_notebook.py"
PLAN = (
    ROOT
    / "docs/experiments/architects_llada_nvarc_v2_step16_ttt_positive2_actual_l4_plan_20260831.json"
)


def load_generator():
    spec = importlib.util.spec_from_file_location("create_llada_l4_smoke", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_is_selected_positive2_deployment_gate() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["panel"]["task_ids"] == ["3dc255db", "c7f57c3e"]
    assert plan["panel"]["query_count"] == 2
    assert plan["ttt"]["evaluation_checkpoints"] == [0, 16, 64]
    assert plan["label_safety"]["test_outputs_used_for_training"] is False
    assert plan["label_safety"]["test_outputs_used_for_generation"] is False
    assert plan["promotion"]["requires_total_wall_seconds_at_most"] == 1800
    assert plan["promotion"]["requires_cuda_reserved_bytes_at_most"] == 24_696_061_952
    assert plan["runtime"]["package_manifest_sha256"] == (
        "397eae9761fd37eda7ca9fcfaa11ce4c2ab033a24c63884e46690387b4bb496b"
    )


def test_notebook_is_private_offline_smoke_only_and_syntax_valid() -> None:
    module = load_generator()
    notebook = module.build_notebook()
    metadata = notebook["metadata"]
    assert metadata["architects_llada_actual_l4_smoke"]["submission_authorized"] is False
    assert metadata["kaggle"]["accelerator"] == "nvidiaL4"
    assert metadata["kaggle"]["isInternetEnabled"] is False
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    ast.parse(code)
    assert 'env["CUDA_VISIBLE_DEVICES"] = "0"' in code
    assert "len(gpu_inventory) != 4" in code
    assert "arc-agi_evaluation_challenges.json" in code
    assert "test label exposed to notebook" in code
    assert "--solutions" not in code
    assert "submission_authorized\": False" in code
    assert "source__run_architects_llada_ttt_curve.py" in code
    assert "adapter__adapter_model.safetensors" in code
    assert "package manifest identity mismatch" in code
    assert "runtime overlay identity mismatch" in code
