from __future__ import annotations

import json

from scripts.create_qwen_giotto_ensemble_notebook import OUTPUT_NOTEBOOK, build_notebook


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))


def test_qwen_giotto_notebook_contract():
    notebook = build_notebook()
    source = _source(notebook)

    assert "nvarc_qwen3_4b,giotto_longt5_submission_best" in source
    assert '"NVARC_CONSENSUS_POLICY": "qwen_giotto_agreement"' in source
    assert '"NVARC_CONSENSUS_QWEN_GIOTTO_AGREEMENT_TOP_K": "8"' in source
    assert '"NVARC_CONSENSUS_QWEN_GIOTTO_MIN_OCCURRENCE": "5"' in source
    assert '"NVARC_CONFIDENCE_FILTER_ENABLED": "false"' in source
    assert '"MODEL_TIME_LIMIT_PROPORTIONAL": "true"' in source
    assert '"MODEL_TIME_WEIGHTS": "0.55,0.45"' in source
    assert '"GIOTTO_NUM_PROCS": "4"' in source
    assert '"GIOTTO_GENERATION_NUM_VIEWS": "12"' in source
    assert '"GIOTTO_GENERATION_BEAM_SIZE": "5"' in source
    assert '"GIOTTO_RERANK_POLICY": "score_first"' in source
    assert '"GIOTTO_CANDIDATE_POOL_TOP_K": "12"' in source
    assert "codet5_large" not in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_generated_qwen_giotto_notebook_matches_builder():
    assert OUTPUT_NOTEBOOK.exists()
    on_disk = json.loads(OUTPUT_NOTEBOOK.read_text())
    assert on_disk == build_notebook()


def test_qwen_giotto_notebook_code_cells_compile():
    notebook = build_notebook()
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        compile("".join(cell.get("source", [])), f"ensemble-cell-{index}", "exec")
