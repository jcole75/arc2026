from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import nbformat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_nvfp4_opencode_bounded_20260919 as builder  # noqa: E402


def source(notebook: dict, index: int) -> str:
    return "".join(notebook["cells"][index].get("source", []))


def test_bounded_policy_and_publication_repair_are_frozen():
    notebook = builder.build_notebook()
    runtime = source(notebook, 17)
    constants, _ = builder.base._literal_assignment(runtime, "CONSTANTS")
    metadata = constants["METADATA"]

    assert '"--stage-timeout", "4200"' in runtime
    assert '"--max-unmodified-solver-steps", "10"' in runtime
    assert '"--no-write-rescue-timeout", "600"' in runtime
    assert '"--no-write-rescue-variant", "medium"' in runtime
    assert '"--no-write-rescue-max-steps", "8"' in runtime
    assert '"--solver-tool-first"' in runtime
    assert '"--no-task-timeout"' not in runtime
    assert '"--global-stop-unix"' in runtime
    assert "publication_deadline(" in runtime
    assert "completed prediction removed or changed" in runtime
    assert metadata["opencode_policy"] == "c16-stage70-rescue10-multitest-first"
    assert metadata["publication_drain_seconds"] == 120
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_notebook_parses_and_matches_generated_artifact():
    notebook = builder.build_notebook()
    nbformat.validate(nbformat.from_dict(notebook))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = source(notebook, index)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text, filename=f"cell-{index}")

    subprocess.run([sys.executable, str(Path(builder.__file__))], check=True)
    assert json.loads(builder.OUTPUT.read_text()) == builder.build_notebook()
    metadata = json.loads((builder.DIST / "kernel-metadata.json").read_text())
    assert metadata["machine_shape"] == "NvidiaL4"
    assert "jcole75/qwen38-27b-nvfp4-hf-snapshot" in metadata["dataset_sources"]
    assert metadata["model_sources"] == [
        "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
    ]
