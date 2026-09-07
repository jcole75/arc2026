from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_codet5_large_groupwise_task_id_ttt as runner  # noqa: E402
from seq2seq_groupwise_task_id import GroupwiseTaskResidual  # noqa: E402


def test_parser_is_challenges_only() -> None:
    destinations = {action.dest for action in runner.build_parser()._actions}
    assert "challenges" in destinations
    assert "solutions" not in destinations


def test_input_only_prompt_contains_no_support_board() -> None:
    prompt = runner.input_only_prompt([[1, 2], [3, 4]])
    assert "no_valid_train_examples" in prompt
    assert "tinput1 12 34" in prompt
    assert "toutput1" in prompt


def test_groups_preserve_fixed_order() -> None:
    assert runner.consecutive_groups(["a", "b", "c", "d", "e"], 2) == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]


def test_source_snapshot_is_complete_and_refuses_reuse(tmp_path: Path) -> None:
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("a")
    second.write_text("b")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    receipt = runner.snapshot_sources(
        run_dir, {"scripts/a.py": first, "src/b.py": second}
    )
    assert set(receipt) == {"scripts/a.py", "src/b.py"}
    assert (run_dir / receipt["scripts/a.py"]["snapshot"]).read_text() == "a"
    try:
        runner.snapshot_sources(run_dir, {"scripts/a.py": first})
    except ValueError as exc:
        assert "already exists" in str(exc)
    else:
        raise AssertionError("expected source-snapshot reuse rejection")


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(8, 3)

    def get_input_embeddings(self) -> nn.Module:
        return self.embedding


def test_no_id_and_zero_id_use_equal_encoder_embeddings() -> None:
    model = _TinyModel()
    batch = {
        "input_ids": torch.tensor([[1, 2], [3, 4]]),
        "attention_mask": torch.ones(2, 2, dtype=torch.long),
        "labels": torch.tensor([[5], [6]]),
    }
    ids = torch.tensor([0, 3])
    residuals = GroupwiseTaskResidual(tasks=2, views=2, hidden_size=3, mode="factorized")
    no_id = runner.model_inputs(model, batch, None, ids)
    zero_id = runner.model_inputs(model, batch, residuals, ids)
    assert set(no_id) == {"inputs_embeds", "attention_mask", "labels"}
    assert torch.equal(no_id["inputs_embeds"], zero_id["inputs_embeds"])
    assert torch.equal(no_id["labels"], batch["labels"])


def test_rank_grids_returns_majority_and_runner_up() -> None:
    first, second = runner.rank_grids([[[1]], [[2]], [[1]]])
    assert first == [[1]]
    assert second == [[2]]


def test_tiny_t5_forward_backward_and_generate_accept_conditioned_embeddings() -> None:
    from peft import LoraConfig, TaskType, get_peft_model

    base = T5ForConditionalGeneration(
        T5Config(
            vocab_size=32,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
            tie_word_embeddings=False,
        )
    )
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=2,
            lora_alpha=2,
            target_modules=runner.LORA_TARGETS,
        ),
    )
    model.eval()
    batch = {
        "input_ids": torch.tensor([[2, 3, 4], [5, 6, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "labels": torch.tensor([[7, 1], [8, 1]]),
    }
    ids = torch.tensor([0, 3])
    residuals = GroupwiseTaskResidual(tasks=2, views=2, hidden_size=16, mode="factorized")
    no_id = model(**runner.model_inputs(model, batch, None, ids)).logits
    zero_id_inputs = runner.model_inputs(model, batch, residuals, ids)
    zero_id_output = model(**zero_id_inputs)
    assert torch.equal(no_id, zero_id_output.logits)
    zero_id_output.loss.backward()
    assert residuals.task.grad is not None
    generated = model.generate(
        inputs_embeds=zero_id_inputs["inputs_embeds"].detach(),
        attention_mask=batch["attention_mask"],
        max_new_tokens=2,
    )
    assert generated.shape == (2, 3)
