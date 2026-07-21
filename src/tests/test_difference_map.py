from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from src.modules.dataset_generator import prep_ttt_dataset
from src.modules.difference_map import (
    DifferenceMapHead,
    attach_difference_map_head,
    build_difference_map_metadata,
    load_difference_map_head,
    save_difference_map_head,
    token_aligned_difference_labels,
)
from src.modules.pipeline_orchestrator import _build_pretraining_dataset
from src.modules.rearc_pretraining import puzzle_to_records
from src.modules.training_worker import EnhancedSeq2SeqTrainer


class _CharacterOffsetTokenizer:
    def __call__(
        self,
        text,
        max_length=None,
        truncation=False,
        padding=False,
        return_offsets_mapping=False,
    ):
        del padding
        chars = list(str(text))
        ids = [ord(char) + 10 for char in chars] + [1]
        offsets = [(idx, idx + 1) for idx in range(len(chars))] + [(0, 0)]
        if truncation and max_length is not None:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"d_model": 8})()
        self.proj = nn.Linear(8, 8)


class _PeftLikeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(peft_type="LORA")
        self.base_model = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(d_model=8))
        )
        self.proj = nn.Linear(8, 8)


def test_difference_map_metadata_masks_shape_changes():
    metadata = build_difference_map_metadata([[1, 2], [3, 4]], [[1, 9], [3, 0]])
    assert metadata["difference_map_labels"] == [0, 1, 0, 1]
    assert metadata["difference_map_target_values"] == [1, 9, 3, 0]

    shape_change = build_difference_map_metadata([[1, 2]], [[1], [2]])
    assert shape_change["difference_map_labels"] == []
    assert shape_change["difference_map_target_values"] == []


def test_difference_map_labels_align_only_to_grid_cell_tokens():
    tokenizer = _CharacterOffsetTokenizer()
    target = " Output 2x2: 1 2 3 4."
    token_ids = tokenizer(target)["input_ids"]

    aligned = token_aligned_difference_labels(
        tokenizer,
        target,
        token_ids,
        target_values=[1, 2, 3, 4],
        difference_labels=[0, 1, 1, 0],
        max_length=128,
    )

    supervised = [(target[idx], label) for idx, label in enumerate(aligned[:-1]) if label != -100]
    assert supervised == [("1", 0), ("2", 1), ("3", 1), ("4", 0)]


def test_ttt_dataset_preserves_exact_difference_map_metadata():
    train_ds, _ = prep_ttt_dataset(
        [
            {
                "prompt": "prompt",
                "target": " Output 2x2: 1 2 3 4.",
                "target_grid": [[1, 2], [3, 4]],
                "prompt_task": {"train": [], "test": [{"input": [[1, 0], [3, 9]]}]},
            }
        ],
        test_size=0.0,
    )

    assert train_ds["difference_map_labels"] == [[0, 1, 0, 1]]
    assert train_ds["difference_map_target_values"] == [[1, 2, 3, 4]]


def test_pretraining_records_preserve_grids_and_build_difference_metadata():
    records = puzzle_to_records(
        {
            "task_id": "sample",
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[1, 0]], "output": [[1, 2]]}],
        }
    )
    assert records[0]["input_grid"] == [[1, 0]]
    assert records[0]["output_grid"] == [[1, 2]]

    dataset = _build_pretraining_dataset(records)
    assert dataset["difference_map_labels"] == [[0, 1]]
    assert dataset["difference_map_target_values"] == [[1, 2]]


def test_difference_map_head_is_independent_and_round_trips(tmp_path):
    model = _TinyModel()
    head = attach_difference_map_head(model, head_dim=4, dropout=0.0)
    assert isinstance(head, DifferenceMapHead)
    model_parameter_ids = {id(parameter) for parameter in model.proj.parameters()}
    assert not any(id(parameter) in model_parameter_ids for parameter in head.parameters())

    with torch.no_grad():
        for parameter in head.parameters():
            parameter.fill_(0.25)
    save_difference_map_head(str(tmp_path), model)

    restored = _TinyModel()
    restored_head = attach_difference_map_head(restored, head_dim=4, dropout=0.0)
    assert load_difference_map_head(str(tmp_path), restored)
    for expected, actual in zip(head.parameters(), restored_head.parameters(), strict=True):
        assert torch.equal(expected, actual)


def test_difference_map_head_resolves_hidden_size_through_peft_wrapper():
    model = _PeftLikeModel()

    head = attach_difference_map_head(model, head_dim=4, dropout=0.0)

    assert head.hidden_size == 8


def test_difference_map_head_resolves_nested_encoder_text_config():
    class T5GemmaLikeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="t5gemma2",
                encoder=SimpleNamespace(
                    text_config=SimpleNamespace(hidden_size=8)
                ),
            )
            self.proj = nn.Linear(8, 8)

    head = attach_difference_map_head(T5GemmaLikeModel(), head_dim=4, dropout=0.0)

    assert head.hidden_size == 8


def test_difference_map_head_accepts_bfloat16_hidden_states_with_fp32_weights():
    head = DifferenceMapHead(hidden_size=8, head_dim=4, dropout=0.0).float()
    hidden = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)

    logits = head(hidden)
    logits.sum().backward()

    assert logits.shape == (2, 3)
    assert logits.dtype == torch.float32
    assert hidden.grad is not None


def test_difference_map_loss_backpropagates_through_head_and_decoder():
    model = _TinyModel()
    model.train()
    head = attach_difference_map_head(model, head_dim=4, dropout=0.0)
    trainer = EnhancedSeq2SeqTrainer.__new__(EnhancedSeq2SeqTrainer)
    trainer.difference_map_enabled = True
    trainer.difference_map_loss_weight = 0.2
    trainer.difference_map_positive_weight = 1.5
    trainer._reset_difference_map_stats()
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    outputs = type("Outputs", (), {"decoder_hidden_states": (hidden,)})()
    inputs = {
        "difference_map_labels": torch.tensor(
            [[0, 1, -100, -100], [1, 0, 1, -100]],
            dtype=torch.long,
        )
    }

    loss = trainer._difference_map_loss(model, outputs, inputs)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    assert hidden.grad is not None
    assert any(parameter.grad is not None for parameter in head.parameters())
    assert trainer._difference_map_stats["cells"] == 5
    assert trainer._difference_map_stats["positive_cells"] == 3
