#!/usr/bin/env python3
"""Ensure graph_decode config wiring survives end-to-end plumbing."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.pipeline_orchestrator import build_inference_settings


def test_graph_decode_plumbing():
    model_settings = {
        "general": {
            "max_input_length": 100,
        },
        "inference": {
            "graph_decode": {
                "enabled": True,
                "enforce_header": False,
            },
        },
    }
    settings = build_inference_settings(model_settings, "dummy", airv_enabled=False)
    assert settings["graph_decode"]["enabled"] is True
    assert settings["graph_decode"]["enforce_header"] is False

