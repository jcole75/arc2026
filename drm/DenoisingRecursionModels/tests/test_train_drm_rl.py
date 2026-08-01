from __future__ import annotations

from types import SimpleNamespace

from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
import pytest
import torch
from torch import nn
from train_drm_rl import (
    _restore_boundary_state,
    _snapshot_boundary,
    generate_rollouts,
)


def test_boundary_snapshot_restores_drm_clocks_exactly() -> None:
    state = RecurrentState(
        decode_latent=torch.randn(2, 5, 3),
        scratchpad_latent=torch.randn(2, 5, 3),
        outer_timestep=torch.tensor([0.75, 0.25]),
        mask_fraction=torch.tensor([0.8, 0.3]),
    )
    original_outer = state.outer_timestep.clone()
    original_mask = state.mask_fraction.clone()
    record = _snapshot_boundary(
        step_index=2,
        timestep=250,
        state=state,
        tokens=torch.ones(2, 4, dtype=torch.long),
        position_order=torch.arange(4).expand(2, -1),
        keep_count=3,
    )

    state.outer_timestep.zero_()
    state.mask_fraction.fill_(1)
    restored = _restore_boundary_state(record, device="cpu")

    assert torch.equal(restored.outer_timestep, original_outer)
    assert torch.equal(restored.mask_fraction, original_mask)


def test_boundary_snapshot_rejects_missing_drm_clocks() -> None:
    state = RecurrentState(
        decode_latent=torch.randn(1, 5, 2),
        scratchpad_latent=torch.randn(1, 5, 2),
    )

    with pytest.raises(ValueError, match="outer_timestep and mask_fraction"):
        _snapshot_boundary(
            step_index=0,
            timestep=9,
            state=state,
            tokens=torch.ones(1, 4, dtype=torch.long),
            position_order=torch.arange(4).unsqueeze(0),
            keep_count=1,
        )


class _ClockRecordingCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.masking_scheduler = SimpleNamespace(num_train_timesteps=10)

    def _embed_labels(
        self,
        tokens: torch.Tensor,
        task_prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        token_embeddings = tokens.to(torch.float32).unsqueeze(-1)
        if task_prefix is None:
            return token_embeddings
        return torch.cat((task_prefix, token_embeddings), dim=1)


class _ClockRecordingDRM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _ClockRecordingCore()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=4)
        self.seen_outer_timestep: list[torch.Tensor] = []
        self.seen_mask_fraction: list[torch.Tensor] = []

    def initial_carry(
        self,
        batch: dict[str, torch.Tensor],
    ) -> ACTLoopState:
        batch_size = batch["inputs"].shape[0]
        task_prefix = torch.zeros(batch_size, 1, 1)
        masked = torch.full(
            (batch_size, self.config.seq_len),
            self.config.mask_token_id,
            dtype=torch.long,
        )
        decode_latent = self.core._embed_labels(masked, task_prefix)
        return ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=torch.zeros_like(decode_latent),
                outer_timestep=torch.ones(batch_size),
                mask_fraction=torch.ones(batch_size),
            ),
            step_count=torch.zeros(batch_size, dtype=torch.int32),
            is_halted=torch.zeros(batch_size, dtype=torch.bool),
            active_batch=batch,
            task_prefix=task_prefix,
        )

    def get_drm_inference_timesteps(self) -> list[int]:
        return [8, 3, 1]

    def get_drm_eval_puzzle_prefix(
        self,
        carry: ACTLoopState,
    ) -> torch.Tensor:
        return carry.recurrent_state.decode_latent[:, :1].clone()

    def forward(
        self,
        carry: ACTLoopState,
        batch: dict[str, torch.Tensor],
    ) -> tuple[ACTLoopState, dict[str, torch.Tensor]]:
        assert carry.recurrent_state.outer_timestep is not None
        assert carry.recurrent_state.mask_fraction is not None
        self.seen_outer_timestep.append(
            carry.recurrent_state.outer_timestep.clone()
        )
        self.seen_mask_fraction.append(
            carry.recurrent_state.mask_fraction.clone()
        )
        logits = torch.zeros(
            batch["inputs"].shape[0],
            self.config.seq_len,
            self.config.mask_token_id + 1,
        )
        return carry, {"logits": logits}


def test_rollout_updates_and_records_clocks_from_remasked_grid() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    _, records, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(17),
    )

    assert len(model.seen_outer_timestep) == 3
    torch.testing.assert_close(
        model.seen_outer_timestep[0],
        torch.ones(2),
    )
    torch.testing.assert_close(
        model.seen_outer_timestep[1],
        torch.full((2,), 8 / 9),
    )
    torch.testing.assert_close(
        model.seen_outer_timestep[2],
        torch.full((2,), 3 / 9),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[0],
        torch.ones(2),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[1],
        torch.full((2,), 0.75),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[2],
        torch.full((2,), 0.25),
    )

    assert [record.step_index for record in records] == [1, 2]
    assert torch.equal(
        records[0].outer_timestep,
        model.seen_outer_timestep[1],
    )
    assert torch.equal(
        records[0].mask_fraction,
        model.seen_mask_fraction[1],
    )
    assert torch.equal(
        records[1].outer_timestep,
        model.seen_outer_timestep[2],
    )
    assert torch.equal(
        records[1].mask_fraction,
        model.seen_mask_fraction[2],
    )
