"""Guard the short GPU diagnostic against drift before spending L4 hours."""

import ast
import json
from pathlib import Path
import sys

import nbformat
import torch
import torch.nn.functional as functional


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from create_opencode_l4_short_canary_20260922 import (  # noqa: E402
    MAX_SECONDS,
    _function_source,
    build_notebook,
)


def test_short_canary_contract():
    notebook = build_notebook()
    nbformat.validate(nbformat.from_dict(notebook))
    assert MAX_SECONDS == 1320
    assert len(notebook["cells"]) == 2
    source = "".join(notebook["cells"][1]["source"])
    ast.parse(source)
    assert "--attention-config" in source
    assert '"use_trtllm_attention": False' in source
    assert '"max_seconds": MAX_SECONDS' in source
    assert '"query_labels_read": False' in source
    assert "_arm_deadline()" in source
    assert "MAX_SECONDS = 1320" in source
    assert "BUNDLE_B64" not in source


def test_inline_attention_shim_matches_readable_ensemble_and_cached_decode():
    notebook = build_notebook()
    source = "".join(notebook["cells"][1]["source"])
    ensemble = json.loads(
        (ROOT / "notebooks/arc2026-nvarc-opencode-l4-readable-20260922.ipynb").read_text()
    )
    original = "".join(ensemble["cells"][2]["source"])
    function_source = _function_source(original, "_fallback_flash_attn_func")
    assert function_source == _function_source(source, "_fallback_flash_attn_func")
    scope = {"torch": torch, "_F": functional}
    exec(compile(function_source, "<audited-attention>", "exec"), scope)
    q = torch.zeros((1, 1, 2, 4))
    k = torch.zeros((1, 4, 1, 4))
    v = torch.tensor([0.0, 2.0, 4.0, 6.0]).reshape(1, 4, 1, 1).expand(1, 4, 1, 4)
    run = scope["_fallback_flash_attn_func"]
    assert torch.allclose(run(q, k, v, causal=True), torch.full_like(q, 3.0))
    assert torch.allclose(
        run(q, k, v, causal=True, window_size=(1, 0)), torch.full_like(q, 5.0)
    )
