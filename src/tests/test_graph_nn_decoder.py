#!/usr/bin/env python3
"""Unit tests for the graph NN decoder training scaffold."""

from __future__ import annotations

import os

from src.modules.graph_decode_nn import load_graph_nn_decoder, train_graph_nn_decoder


class DummyDataset:
    def __init__(self, prompts: list[str], answers: list[str], task_keys: list[str], augmentations: list[dict]) -> None:
        self._data = {
            "prompt": prompts,
            "correct_answer": answers,
            "task_key": task_keys,
            "augmentation": augmentations,
        }

    def to_dict(self) -> dict[str, list[str]]:
        return self._data


def _build_ttt_dataset() -> DummyDataset:
    prompts = [
        "Task A prompt text",
        "Task B prompt text",
        "Task C prompt text",
    ]
    answers = [
        "5 2 2 01 01 10",
        "6 2 2 01 12 21",
        "7 3 2 012 01 12 20",
    ]
    task_keys = ["task_a", "task_b", "task_c"]
    augmentations = [
        {"type": "flip"},
        {"type": "rotate"},
        {"type": "color"},
    ]
    return DummyDataset(prompts, answers, task_keys, augmentations)


def test_graph_nn_decoder_training_and_loading(tmp_path):
    dataset = _build_ttt_dataset()
    cfg = {
        "enabled": True,
        "min_confidence": 0.4,
        "apply_after_length": 10,
        "ttt": {
            "learning_rate": 1e-3,
            "max_epochs": 1,
            "batch_size": 2,
            "min_examples": 2,
            "max_examples": 8,
            "negatives_per_positive": 1,
            "checkpoint_name": "graph_nn_unit.pt",
        },
    }
    summary = train_graph_nn_decoder(dataset, cfg, str(tmp_path), model_path=None)
    assert summary["success"] is True
    ckpt_path = summary["checkpoint_path"]
    assert ckpt_path and os.path.exists(ckpt_path)
    assert summary["total_samples"] > summary["positive_examples"]

    helper = load_graph_nn_decoder(ckpt_path, map_location="cpu")
    assert helper is not None
    prompt_vec = helper.zero_prompt_vector()
    metadata_vec = helper.zero_metadata_vector()
    positive_score = helper.score("5 2 2 01 01 10", prompt_vec, metadata_vec)
    negative_score = helper.score("5 2 2 10 10 01", prompt_vec, metadata_vec)
    assert 0.0 <= positive_score <= 1.0
    assert 0.0 <= negative_score <= 1.0
