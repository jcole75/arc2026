from __future__ import annotations

import argparse
import json
from pathlib import Path
import types

import finetune_checkpoint
from omegaconf import OmegaConf
from pretrain import TrainState
import pytest
import torch
import yaml


def test_cli_defaults_to_full_ttt_airv_config() -> None:
    args = finetune_checkpoint._parse_args(
        ["--checkpoint", "source.pt", "--output-dir", "adapted"]
    )
    assert args.config_name == "cfg_full_ttt_airv_eval"
    assert args.adapt_epochs is None
    assert args.max_steps is None
    assert args.ema_rate == 0.999
    assert args.timing_warmup_steps == 0
    assert args.record_step_timings is False
    assert args.gradient_accumulation_steps == 1
    assert args.deterministic is False
    assert args.deterministic_sdpa_backend == "math"


def test_cli_accepts_deterministic_ttt() -> None:
    args = finetune_checkpoint._parse_args(
        [
            "--checkpoint",
            "source.pt",
            "--output-dir",
            "adapted",
            "--deterministic",
            "--deterministic-sdpa-backend",
            "flash",
        ]
    )
    assert args.deterministic is True
    assert args.deterministic_sdpa_backend == "flash"


def test_cli_accepts_short_screen_ema_rate() -> None:
    args = finetune_checkpoint._parse_args(
        [
            "--checkpoint",
            "source.pt",
            "--output-dir",
            "adapted",
            "--ema-rate",
            "0.99",
        ]
    )
    assert args.ema_rate == 0.99


def test_cli_accepts_nonnegative_timing_warmup() -> None:
    args = finetune_checkpoint._parse_args(
        [
            "--checkpoint",
            "source.pt",
            "--output-dir",
            "adapted",
            "--timing-warmup-steps",
            "10",
            "--record-step-timings",
        ]
    )
    assert args.timing_warmup_steps == 10
    assert args.record_step_timings is True

    with pytest.raises(SystemExit):
        finetune_checkpoint._parse_args(
            [
                "--checkpoint",
                "source.pt",
                "--output-dir",
                "adapted",
                "--timing-warmup-steps",
                "-1",
            ]
        )


def test_cli_accepts_positive_gradient_accumulation() -> None:
    args = finetune_checkpoint._parse_args(
        [
            "--checkpoint",
            "source.pt",
            "--output-dir",
            "adapted",
            "--gradient-accumulation-steps",
            "4",
        ]
    )
    assert args.gradient_accumulation_steps == 4
    with pytest.raises(SystemExit):
        finetune_checkpoint._parse_args(
            [
                "--checkpoint",
                "source.pt",
                "--output-dir",
                "adapted",
                "--gradient-accumulation-steps",
                "0",
            ]
        )


def test_throughput_window_counts_examples_without_cuda_step_samples() -> None:
    assert finetune_checkpoint._is_measured_update(
        current_step=10,
        timing_start_step=10,
    )
    assert finetune_checkpoint._is_measured_update(
        current_step=11,
        timing_start_step=10,
    )
    assert not finetune_checkpoint._is_measured_update(
        current_step=9,
        timing_start_step=10,
    )


def test_cli_accepts_repeatable_selective_parameter_filters() -> None:
    args = finetune_checkpoint._parse_args(
        [
            "--checkpoint",
            "source.pt",
            "--output-dir",
            "adapted",
            "--trainable-parameter-substring",
            "refinement_memory_atoms",
            "--trainable-parameter-substring",
            "support_encoder.project.2",
        ]
    )
    assert args.trainable_parameter_substring == [
        "refinement_memory_atoms",
        "support_encoder.project.2",
    ]


def test_selective_parameter_filter_freezes_everything_else() -> None:
    model = torch.nn.ModuleDict(
        {
            "backbone": torch.nn.Linear(3, 3),
            "refinement_memory_atoms": torch.nn.Linear(3, 2),
        }
    )
    selected = finetune_checkpoint._restrict_trainable_parameters(
        model,
        ["refinement_memory_atoms"],
    )

    assert selected == [
        "refinement_memory_atoms.weight",
        "refinement_memory_atoms.bias",
    ]
    assert not any(
        parameter.requires_grad
        for parameter in model["backbone"].parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model["refinement_memory_atoms"].parameters()
    )


def test_selective_parameter_filter_rejects_unmatched_text() -> None:
    with pytest.raises(ValueError, match="matched no parameters"):
        finetune_checkpoint._restrict_trainable_parameters(
            torch.nn.Linear(2, 2),
            ["missing_module"],
        )
def test_stage_overrides_force_fresh_full_weight_ema(tmp_path: Path) -> None:
    source = tmp_path / "step_123"
    source.touch()
    output_dir = tmp_path / "adapted"
    data_path = tmp_path / "dataset"
    config = types.SimpleNamespace(
        freeze_weights=True,
        ema=False,
        ema_rate=0.0,
        save_optimizer_state=True,
        epochs=300_000,
        max_steps=None,
        data_paths=["old"],
        data_paths_test=["old"],
    )
    args = argparse.Namespace(
        checkpoint=source,
        output_dir=output_dir,
        data_path=data_path,
        adapt_epochs=64,
        max_steps=7,
    )

    finetune_checkpoint._apply_stage_overrides(config, args)

    assert config.load_checkpoint == str(source.resolve())
    assert config.checkpoint_path == str(output_dir.resolve())
    assert config.data_paths == [str(data_path.resolve())]
    assert config.data_paths_test == [str(data_path.resolve())]
    assert config.epochs == 64
    assert config.max_steps == 7
    assert config.freeze_weights is False
    assert config.ema is True
    assert config.ema_rate == 0.999
    assert config.save_optimizer_state is False


def test_fresh_train_state_ignores_source_progress() -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    state = finetune_checkpoint._fresh_train_state(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        total_steps=9,
    )
    assert state.step == 0
    assert state.total_steps == 9
    assert state.carry is None
    assert state.optimizers == [optimizer]


def test_resume_target_may_extend_but_not_shrink() -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    helper = finetune_checkpoint.EMAHelper(mu=0.99)
    helper.register(model)
    payload = {
        "stage": "full_weight_ttt_training_state",
        "source_checkpoint": str(Path("source.pt")),
        "total_steps": 4,
        "step": 4,
        "optimizer_state_dicts": [optimizer.state_dict()],
        "ema_state_dict": helper.state_dict(),
    }
    extended = TrainState(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        carry=None,
        step=0,
        total_steps=6,
    )

    finetune_checkpoint._restore_training_state(
        payload,
        extended,
        helper,
        source_checkpoint=Path("source.pt"),
    )
    assert extended.step == 4
    assert extended.total_steps == 6

    shrunken = TrainState(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        carry=None,
        step=0,
        total_steps=3,
    )
    with pytest.raises(ValueError, match="cannot shrink"):
        finetune_checkpoint._restore_training_state(
            payload,
            shrunken,
            helper,
            source_checkpoint=Path("source.pt"),
        )


def test_resume_dataloader_position_is_backward_compatible() -> None:
    assert finetune_checkpoint._resume_dataloader_position(
        {"step": 17}
    ) == (17, "step_legacy_fallback")
    assert finetune_checkpoint._resume_dataloader_position(
        {"step": 17, "dataloader_batches_consumed": 17}
    ) == (17, "dataloader_batches_consumed")
    assert finetune_checkpoint._resume_dataloader_position(
        {
            "step": 17,
            "gradient_accumulation_steps": 4,
            "dataloader_batches_consumed": 68,
        }
    ) == (68, "dataloader_batches_consumed")
    with pytest.raises(ValueError, match="does not match"):
        finetune_checkpoint._resume_dataloader_position(
            {"step": 17, "dataloader_batches_consumed": 19}
        )


def test_resume_dataloader_skips_exact_prefix_across_chunks() -> None:
    class FakeChunkLoader:
        def __init__(self) -> None:
            self.chunks = [[0, 1, 2], [3, 4, 5], [6, 7]]
            self.iterations = 0

        def __iter__(self):
            chunk = self.chunks[self.iterations]
            self.iterations += 1
            return iter(chunk)

    loader = FakeChunkLoader()
    progress = finetune_checkpoint.DataloaderResumeProgress(
        requested_batches=4
    )
    remaining = [
        (chunk_index, list(chunk_iterator))
        for chunk_index, chunk_iterator in (
            finetune_checkpoint._iter_dataloader_chunks_from_offset(
                loader,
                total_chunks=3,
                progress=progress,
            )
        )
    ]

    assert remaining == [(1, [4, 5]), (2, [6, 7])]
    assert progress.skipped_batches == 4
    assert progress.completed_chunks == 3
    assert loader.iterations == 3


def test_resume_dataloader_rejects_offset_past_stream() -> None:
    class FakeChunkLoader:
        def __iter__(self):
            return iter((1, 2))

    progress = finetune_checkpoint.DataloaderResumeProgress(
        requested_batches=5
    )
    with pytest.raises(RuntimeError, match="requested=5 available=4"):
        list(
            finetune_checkpoint._iter_dataloader_chunks_from_offset(
                FakeChunkLoader(),
                total_chunks=2,
                progress=progress,
            )
        )


def test_recovery_checkpoint_persists_dataloader_position(
    tmp_path: Path,
) -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    state = TrainState(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        carry=None,
        step=7,
        total_steps=12,
    )
    helper = finetune_checkpoint.EMAHelper(mu=0.99)
    helper.register(model)
    source = tmp_path / "source.pt"
    source.touch()

    checkpoint = finetune_checkpoint._save_training_state_atomic(
        tmp_path / "adapted",
        state,
        helper,
        source_checkpoint=source,
        effective_config={},
        recent_metrics={},
        keep=1,
    )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    latest = json.loads(
        (checkpoint.parent / "latest_training_state.json").read_text()
    )
    assert payload["format_version"] == 3
    assert payload["dataloader_batches_consumed"] == 7
    assert latest["dataloader_batches_consumed"] == 7


def test_recovery_checkpoint_persists_accumulated_dataloader_position(
    tmp_path: Path,
) -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    state = TrainState(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        carry=None,
        step=7,
        total_steps=12,
    )
    helper = finetune_checkpoint.EMAHelper(mu=0.99)
    helper.register(model)
    source = tmp_path / "source.pt"
    source.touch()

    checkpoint = finetune_checkpoint._save_training_state_atomic(
        tmp_path / "adapted",
        state,
        helper,
        source_checkpoint=source,
        effective_config={},
        recent_metrics={},
        keep=1,
        gradient_accumulation_steps=4,
    )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["gradient_accumulation_steps"] == 4
    assert payload["dataloader_batches_consumed"] == 28


def test_merge_accumulation_metrics_preserves_effective_batch_mean() -> None:
    merged = finetune_checkpoint._merge_accumulation_metrics(
        [
            {"train/lm_loss": 0.25, "train/accuracy": 0.5, "train/lr": 1e-4},
            {"train/lm_loss": 0.75, "train/accuracy": 1.0, "train/lr": 1e-4},
        ],
        [8, 24],
    )
    assert merged["train/lm_loss"] == pytest.approx(1.0)
    assert merged["train/accuracy"] == pytest.approx(0.875)
    assert merged["train/lr"] == pytest.approx(1e-4)


def test_logical_batch_is_materialized_before_microbatch_slicing() -> None:
    logical = {
        "inputs": torch.arange(32 * 3).reshape(32, 3),
        "labels": torch.arange(32 * 3).reshape(32, 3) + 1000,
        "support_inputs": torch.arange(32 * 2 * 3).reshape(32, 2, 3),
        "support_mask": torch.ones((32, 2), dtype=torch.bool),
        "puzzle_identifiers": torch.repeat_interleave(torch.arange(8), 4),
    }
    loader = finetune_checkpoint._LogicalBatchMicrobatchLoader(
        [("all", logical, 32)],
        microbatch_size=8,
        accumulation_steps=4,
    )

    rows = list(loader)

    assert len(rows) == 4
    assert all(set_name == "all" and effective == 8 for set_name, _, effective in rows)
    for key, expected in logical.items():
        assert torch.equal(torch.cat([batch[key] for _, batch, _ in rows]), expected)


def test_logical_batch_loader_rejects_independent_microbatches() -> None:
    loader = finetune_checkpoint._LogicalBatchMicrobatchLoader(
        [("all", {"inputs": torch.zeros((8, 3))}, 8)],
        microbatch_size=8,
        accumulation_steps=4,
    )

    with pytest.raises(ValueError, match="logical training batch is not full"):
        list(loader)


def test_accumulation_microbatches_commit_one_optimizer_update(monkeypatch) -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    state = TrainState(
        model=model,
        optimizers=[optimizer],
        optimizer_lrs=[0.1],
        carry=None,
        step=0,
        total_steps=1,
    )

    def fake_train_batch(config, train_state, batch, global_batch_size, rank, world_size):
        train_state.step += 1
        loss = ((train_state.model(batch) - 0.0) ** 2).sum()
        (loss / global_batch_size).backward()
        for item in train_state.optimizers:
            item.step()
            item.zero_grad()
        return {"train/lm_loss": loss.detach() / global_batch_size, "train/lr": 0.1}

    monkeypatch.setattr(finetune_checkpoint, "train_batch", fake_train_batch)
    first = finetune_checkpoint._run_accumulation_microbatch(
        None,
        state,
        torch.ones((2, 1)),
        optimizer_batch_size=4,
        apply_optimizer_update=False,
    )
    assert first is not None
    assert state.step == 0
    assert model.weight.item() == pytest.approx(1.0)
    assert model.weight.grad is not None

    finetune_checkpoint._run_accumulation_microbatch(
        None,
        state,
        torch.ones((2, 1)),
        optimizer_batch_size=4,
        apply_optimizer_update=True,
    )
    assert state.step == 1
    assert model.weight.item() == pytest.approx(0.8)
    assert model.weight.grad is None


def test_checkpoint_step_prefers_payload_then_filename() -> None:
    assert finetune_checkpoint._checkpoint_step({"step": 42}, Path("step_10")) == 42
    assert finetune_checkpoint._checkpoint_step(None, Path("step_10")) == 10
    assert finetune_checkpoint._checkpoint_step({}, Path("weights.pt")) == 0


def test_source_config_loads_checkpoint_sibling(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    checkpoint.touch()
    expected = {"arch": {"hidden_size": 1024}, "global_batch_size": 128}
    (tmp_path / "all_config.yaml").write_text(
        yaml.safe_dump(expected),
        encoding="utf-8",
    )
    config, path = finetune_checkpoint._source_config(checkpoint, {"step": 15})
    assert config == expected
    assert path == (tmp_path / "all_config.yaml").resolve()


def test_epoch_chunks_divide_arbitrary_short_runs() -> None:
    assert finetune_checkpoint._epoch_chunk_size(300_000, 10_000) == 10_000
    assert finetune_checkpoint._epoch_chunk_size(15_000, 10_000) == 5_000
    assert finetune_checkpoint._epoch_chunk_size(64, 10_000) == 64


def test_jsonable_normalizes_omegaconf_list_extras() -> None:
    config = OmegaConf.create({"pass_Ks": [1, 2, 1000]})
    normalized = finetune_checkpoint._jsonable(config)
    assert normalized == {"pass_Ks": [1, 2, 1000]}
    assert yaml.safe_load(yaml.safe_dump(normalized)) == normalized


def test_ema_state_dict_does_not_mutate_live_model() -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.register_buffer("counter", torch.tensor([2.0]))

    model = TinyModel()
    helper = finetune_checkpoint.EMAHelper(mu=0.999)
    helper.register(model)
    with torch.no_grad():
        model.weight.fill_(9.0)
        model.counter.fill_(3.0)

    state_dict = finetune_checkpoint._ema_model_state_dict(model, helper)

    torch.testing.assert_close(state_dict["weight"], torch.tensor([1.0]))
    torch.testing.assert_close(state_dict["counter"], torch.tensor([3.0]))
    torch.testing.assert_close(model.weight, torch.tensor([9.0]))


def test_ema_state_dict_preserves_frozen_external_parameters() -> None:
    class TinyHybrid(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.tensor([1.0]))
            self.encoder = torch.nn.Parameter(
                torch.tensor([2.0]), requires_grad=False
            )

    model = TinyHybrid()
    helper = finetune_checkpoint.EMAHelper(mu=0.999)
    helper.register(model)
    with torch.no_grad():
        model.adapter.fill_(9.0)
        model.encoder.fill_(7.0)

    state_dict = finetune_checkpoint._ema_model_state_dict(model, helper)

    torch.testing.assert_close(state_dict["adapter"], torch.tensor([1.0]))
    torch.testing.assert_close(state_dict["encoder"], torch.tensor([7.0]))


def test_selective_ema_carries_frozen_parameters_unchanged() -> None:
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2),
        torch.nn.Linear(2, 1),
    )
    model[0].requires_grad_(False)
    helper = finetune_checkpoint.EMAHelper(mu=0.9)
    helper.register(model)
    finetune_checkpoint._complete_ema_shadow(model, helper)
    frozen_before = model[0].weight.detach().clone()

    with torch.no_grad():
        model[1].weight.add_(1.0)
    helper.update(model)
    state = finetune_checkpoint._ema_model_state_dict(model, helper)

    torch.testing.assert_close(state["0.weight"], frozen_before)
    assert set(helper.shadow) == {
        "0.weight",
        "0.bias",
        "1.weight",
        "1.bias",
    }


def test_eval_interval_boundary_detection() -> None:
    assert finetune_checkpoint._is_interval_boundary(10_000, 10_000)
    assert finetune_checkpoint._is_interval_boundary(30_000, 10_000)
    assert not finetune_checkpoint._is_interval_boundary(15_000, 10_000)
    assert not finetune_checkpoint._is_interval_boundary(10_000, None)


def test_atomic_ema_checkpoint_is_evaluator_compatible(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2)
    state = TrainState(
        model=model,
        optimizers=[],
        optimizer_lrs=[],
        carry=None,
        step=7,
        total_steps=7,
    )
    source = tmp_path / "source" / "step_15000"
    source.parent.mkdir()
    source.touch()

    checkpoint = finetune_checkpoint._save_ema_checkpoint_atomic(
        tmp_path / "adapted",
        state,
        source_checkpoint=source,
        source_step=15_000,
        ema_rate=0.999,
        effective_config={"freeze_weights": False},
    )

    payload = torch.load(checkpoint, map_location="cpu")
    assert payload["model_state_dict"].keys() == model.state_dict().keys()
    assert payload["stage"] == "full_weight_ttt"
    assert payload["step"] == 7
    assert payload["source_step"] == 15_000
    assert payload["ema"] is True
    assert payload["is_final"] is True
    assert payload["adapt_epoch_boundary"] is None
    assert "optimizer_state_dicts" not in payload
    latest = json.loads((checkpoint.parent / "latest_checkpoint.json").read_text())
    assert latest["checkpoint"] == "step_7"
    assert not list(checkpoint.parent.glob("*.tmp-*"))
