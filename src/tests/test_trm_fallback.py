from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

try:
    from src.modules.inference_worker import GenerationConfig, _build_trm_context
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.inference_worker import GenerationConfig, _build_trm_context  # type: ignore


def test_build_trm_context_skips_missing_attention_trm_weights(tmp_path):
    model = SimpleNamespace(config=SimpleNamespace(d_model=16))
    worker_settings = {
        "refine_mode": "latent",
        "trm": {
            "enabled": True,
            "use_decoder_module": False,
        },
    }

    context = _build_trm_context(
        worker_settings,
        GenerationConfig(),
        model=model,
        model_path=str(tmp_path),
        device=torch.device("cpu"),
        rank=0,
    )

    assert context.enabled is False


def test_build_trm_context_skips_missing_decoder_trm_weights(tmp_path):
    model = SimpleNamespace(config=SimpleNamespace(d_model=16, vocab_size=32128))
    worker_settings = {
        "refine_mode": "latent",
        "trm": {
            "enabled": True,
            "use_decoder_module": True,
        },
    }

    context = _build_trm_context(
        worker_settings,
        GenerationConfig(),
        model=model,
        model_path=str(tmp_path),
        device=torch.device("cpu"),
        rank=0,
    )

    assert context.enabled is False
