from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _gather_particles,
    _parse_boundaries,
    _rank_distinct,
    generate_particle_rollouts,
)


def test_parse_smc_boundaries_requires_sorted_interior_actions() -> None:
    assert _parse_boundaries("4,8,12", inference_steps=16) == (4, 8, 12)
    for raw in ("", "8,4", "4,4", "0,4", "4,16"):
        with pytest.raises(ValueError):
            _parse_boundaries(raw, inference_steps=16)


def test_gather_smc_particles_preserves_prompt_groups() -> None:
    values = torch.tensor(
        [[0, 10], [1, 11], [2, 12], [100, 110], [101, 111], [102, 112]]
    )
    ancestors = torch.tensor([[2, 2, 0], [1, 0, 1]])
    gathered = _gather_particles(values, ancestors)
    assert gathered is not None
    assert gathered.tolist() == [
        [2, 12],
        [2, 12],
        [0, 10],
        [101, 111],
        [100, 110],
        [101, 111],
    ]


def test_rank_distinct_places_unique_second_candidate_before_duplicate() -> None:
    predictions = torch.tensor([[[1, 2], [1, 2], [3, 4], [5, 6]]])
    scores = torch.tensor([[-0.1, -0.2, -0.3, -0.4]])
    ranked, ranked_scores = _rank_distinct(predictions, scores)
    assert ranked.tolist() == [[[1, 2], [3, 4], [5, 6], [1, 2]]]
    torch.testing.assert_close(ranked_scores, torch.tensor([[-0.1, -0.3, -0.4, -0.2]]))


def test_smc_diagnostic_source_preserves_support_only_equal_call_contract() -> None:
    source = (
        Path(__file__).parents[1] / "scripts" / "diagnose_self_rewarding_smc.py"
    ).read_text(encoding="utf-8")
    assert 'data_path / "train"' in source
    assert 'data_path / "test"' not in source
    assert '"query_labels_loaded": False' in source
    assert '"optimizer_updates": 0' in source
    assert '"equal_model_row_forward_calls"' in source
    assert "prompt_count * particles * len(timesteps)" in source
    assert "resampling_enabled=(" in source
    assert "support dataloader coverage is incomplete" in source
    assert "boundary_resampled = resampled.index_select" in source
    assert '"resampled_prompt_fraction_by_boundary"' in source
    assert '"mean_ess_by_action"' in source


def test_canonical_support_loader_enumerates_pairs_and_leaves_self_out(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train"
    train.mkdir()
    (train / "dataset.json").write_text(
        '{"ignore_label_id": 0}', encoding="utf-8"
    )
    import numpy as np

    np.save(train / "all__inputs.npy", np.array([[1, 0], [2, 0], [3, 0]], dtype=np.uint8))
    np.save(train / "all__labels.npy", np.array([[4, 0], [5, 0], [6, 0]], dtype=np.uint8))
    np.save(train / "all__puzzle_identifiers.npy", np.array([10, 11], dtype=np.int32))
    np.save(train / "all__puzzle_indices.npy", np.array([0, 2, 3], dtype=np.int32))

    batches = _canonical_support_batches(
        tmp_path,
        batch_size=2,
        max_prompts=3,
        support_max_examples=2,
    )
    assert [batch["inputs"].shape[0] for batch in batches] == [2, 1]
    first = batches[0]
    assert first["puzzle_identifiers"].tolist() == [10, 10]
    assert first["support_mask"].tolist() == [[True, False], [True, False]]
    assert first["support_inputs"][0, 0].tolist() == [2, 0]
    assert first["support_inputs"][1, 0].tolist() == [1, 0]
    assert first["labels"].tolist() == [[4, -100], [5, -100]]
    assert not bool(batches[1]["support_mask"].any())


class _FakeSMCCore:
    puzzle_emb_len = 0
    masking_scheduler = SimpleNamespace(num_train_timesteps=1000)

    @staticmethod
    def _embed_labels(tokens: torch.Tensor, _task_prefix) -> torch.Tensor:
        return tokens.to(torch.float32).unsqueeze(-1).expand(-1, -1, 3)


class _FakeSMCModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _FakeSMCCore()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=2)

    @staticmethod
    def get_drm_inference_timesteps() -> list[int]:
        return [500, 0]

    def initial_carry(self, batch: dict[str, torch.Tensor]) -> ACTLoopState:
        batch_size = batch["inputs"].shape[0]
        latent = torch.zeros(batch_size, 2, 3)
        return ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=latent.clone(),
                scratchpad_latent=latent.clone(),
                outer_timestep=torch.ones(batch_size),
                mask_fraction=torch.ones(batch_size),
            ),
            step_count=torch.zeros(batch_size, dtype=torch.int32),
            is_halted=torch.zeros(batch_size, dtype=torch.bool),
            active_batch=batch,
            task_prefix=None,
        )

    @staticmethod
    def get_drm_eval_puzzle_prefix(carry: ACTLoopState) -> torch.Tensor:
        return carry.recurrent_state.decode_latent[:, :0]

    def forward(
        self, *, carry: ACTLoopState, batch: dict[str, torch.Tensor]
    ) -> tuple[ACTLoopState, dict[str, torch.Tensor]]:
        batch_size = batch["inputs"].shape[0]
        logits = torch.zeros(batch_size, 2, 5)
        logits[..., 4] = -20
        # The first particle is sharply confident and the second diffuse,
        # forcing low ESS at the first eligible boundary.
        logits[0::2, :, 1] = 8
        next_carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=carry.recurrent_state.decode_latent + 1,
                scratchpad_latent=carry.recurrent_state.scratchpad_latent + 1,
                outer_timestep=carry.recurrent_state.outer_timestep,
                mask_fraction=carry.recurrent_state.mask_fraction,
            ),
            step_count=carry.step_count + 1,
            is_halted=carry.is_halted,
            active_batch=batch,
            task_prefix=carry.task_prefix,
        )
        return next_carry, {"logits": logits}


def test_generate_particle_rollouts_executes_full_state_resampling_on_cpu() -> None:
    result = generate_particle_rollouts(
        _FakeSMCModel(),
        {
            "inputs": torch.zeros(1, 2, dtype=torch.long),
            "labels": torch.ones(1, 2, dtype=torch.long),
        },
        particles=2,
        token_temperature=1.0,
        tau_threshold=0.9,
        ess_threshold_fraction=1.0,
        resample_boundaries=(1,),
        enable_resampling=True,
        generator=torch.Generator().manual_seed(4),
    )
    assert result["predictions"].shape == (1, 2, 2)
    assert not bool((result["predictions"] == 4).any())
    assert result["model_row_forward_calls"].item() == 4
    assert result["resampled"].shape == (1, 2)
    assert bool(result["resampled"][0, 0])
    assert result["lineage"].shape == (1, 2, 2)
