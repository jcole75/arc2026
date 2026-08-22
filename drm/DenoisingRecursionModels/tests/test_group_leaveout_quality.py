from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from scripts.analyze_drm_group_leaveout_quality import (
    group_leaveout_probability,
    rank_error_counts,
    structured_group_masks,
    token_probability,
)
import torch


def test_structured_group_masks_partition_canvas() -> None:
    groups = structured_group_masks(grid_size=6, block_size=2)

    assert groups["row"].shape == (6, 36)
    assert groups["column"].shape == (6, 36)
    assert groups["block2"].shape == (9, 36)
    for masks in groups.values():
        assert torch.equal(masks.sum(dim=0), torch.ones(36, dtype=torch.long))


def test_token_probability_excludes_mask_class() -> None:
    logits = torch.tensor([[[1.0, 0.0, 20.0], [0.0, 2.0, 20.0]]])
    tokens = torch.tensor([[0, 1]])

    probability = token_probability(logits, tokens, mask_token_id=2)

    assert torch.allclose(
        probability,
        torch.tensor([[[1.0, 0.0], [0.0, 2.0]]]).softmax(dim=-1).diagonal(dim1=1, dim2=2),
    )


def test_rank_error_counts_selects_lowest_quality_candidates() -> None:
    counts = rank_error_counts(
        torch.tensor([[0.9, 0.1, 0.2, 0.8]]),
        torch.tensor([[True, False, False, True]]),
        torch.tensor([[True, True, True, False]]),
        fraction=0.5,
    )

    assert counts == {"selected": 2, "errors": 2, "candidate_errors": 2}


def test_group_leaveout_probability_restores_partition_order() -> None:
    class FakeModel:
        config = SimpleNamespace(mask_token_id=2)
        core = SimpleNamespace(
            masking_scheduler=SimpleNamespace(num_train_timesteps=100)
        )

        @staticmethod
        def initial_carry(batch):
            return batch["inputs"]

        @staticmethod
        def initialize_drm_refinement_carry(
            _carry, state_tokens, *, initial_timestep, mask_token_id
        ):
            assert initial_timestep == 50
            assert mask_token_id == 2
            return state_tokens

        @staticmethod
        def __call__(*, carry, batch):
            del batch
            positions = torch.arange(carry.shape[1], dtype=torch.float32)
            logits = torch.stack(
                [positions, torch.zeros_like(positions), torch.full_like(positions, -9.0)],
                dim=-1,
            ).expand(carry.shape[0], -1, -1)
            return carry, {"logits": logits}

    draft = torch.zeros((2, 4), dtype=torch.long)
    scores, calls = group_leaveout_probability(
        FakeModel(),
        {"inputs": torch.zeros((2, 4), dtype=torch.long)},
        draft,
        structured_group_masks(grid_size=2, block_size=1)["row"],
        chunk_size=1,
    )

    expected = torch.softmax(
        torch.stack(
            [torch.arange(4, dtype=torch.float32), torch.zeros(4)], dim=-1
        ),
        dim=-1,
    )[:, 0]
    assert calls == 2
    assert torch.allclose(scores, expected.expand_as(scores))


def test_group_leaveout_launcher_is_support_only_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_local_w2048_group_leaveout_quality.sh"
    ).read_text(encoding="utf-8")
    diagnostic = (
        root / "scripts" / "analyze_drm_group_leaveout_quality.py"
    ).read_text(encoding="utf-8")

    assert "arc2_holdout30_aug0_seed626262" in launcher
    assert "GT_MARGIN_ORDER_GAP_COMPLETE" in launcher
    assert "--drafts-per-prompt 2" in launcher
    assert '"draft_generation": "native full DRM denoising trajectory"' in diagnostic
    assert '"data_split": "support outputs only"' in diagnostic
    assert '"query_labels_loaded": False' in diagnostic
    assert '"drm_parameter_updates": 0' in diagnostic
    assert '"scores_deployable_after_gate": True' in diagnostic
