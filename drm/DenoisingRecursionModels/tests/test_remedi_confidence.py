from pathlib import Path
from types import SimpleNamespace

import torch

from models.losses import IGNORE_LABEL_ID
from scripts.train_drm_remedi_confidence import (
    collect_remedi_sft_examples,
    remedi_confidence_gate,
)


def _row(*, auc: float, recall: float, brier: float) -> dict[str, float | int]:
    return {
        "auc": auc,
        "brier": brier,
        "positive_cells": 40,
        "negative_cells": 40,
        "error_recall_at_one": recall,
        "error_precision_at_one": recall,
        "groups": 40,
    }


def test_remedi_confidence_gate_requires_margin_over_every_baseline() -> None:
    report = {
        "visible_correctness": {
            "remedi": _row(auc=0.91, recall=0.80, brier=0.10),
            "current_probability": _row(auc=0.80, recall=0.60, brier=0.18),
            "top_token_confidence": _row(auc=0.82, recall=0.62, brier=0.17),
            "margin": _row(auc=0.78, recall=0.55, brier=0.19),
            "negative_entropy": _row(auc=0.77, recall=0.50, brier=0.20),
        },
        "soft_targets": {},
    }
    assert remedi_confidence_gate(report)["passed"]

    report["visible_correctness"]["top_token_confidence"]["auc"] = 0.90
    assert not remedi_confidence_gate(report)["passed"]


def test_remedi_launcher_is_serialized_and_keeps_solver_frozen() -> None:
    source = Path("scripts/run_gh200_w2048_remedi_confidence.sh").read_text()
    trainer = Path("scripts/train_drm_remedi_confidence.py").read_text()
    assert "DTREERPO_DISTILL_COMPLETE" in source
    assert "DTREERPO_DISTILL_SKIPPED" in source
    assert "train_drm_remedi_confidence.py" in source
    assert "drm_parameter_updates=0" in source
    assert "--replacement-scale 0.1" in source
    assert "--prompt-batch-size \"$PROMPT_BATCH\"" in source
    assert "--prism-quality-head-checkpoint" in source
    assert "trajectory_rl=deferred until confidence SFT passes both causal gates" in source
    assert 'default="uniform_remedi"' in trainer
    assert 'choices=("uniform_remedi", "lookback")' in trainer
    assert "sample_backplay_arc_states" in trainer
    assert "inject_backplay_arc_artifacts" in trainer
    assert 'examples["loss_mask"]' in trainer
    assert '"artifact_cohorts"' in trainer
    for name in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
        assert name in trainer


class _BackplayFakeDrm:
    def __init__(self) -> None:
        self.config = SimpleNamespace(mask_token_id=5)
        self.core = SimpleNamespace(
            masking_scheduler=SimpleNamespace(num_train_timesteps=100),
            puzzle_emb_len=2,
        )

    def initial_carry(self, batch):
        batch_size = batch["labels"].shape[0]
        return SimpleNamespace(task_prefix=torch.zeros(batch_size, 2, 4))

    def initialize_drm_refinement_carry(
        self,
        carry,
        draft_grid_tokens,
        *,
        initial_timestep,
        mask_token_id,
    ):
        assert 1 <= initial_timestep <= 100
        assert mask_token_id == 5
        return SimpleNamespace(tokens=draft_grid_tokens, task_prefix=carry.task_prefix)

    def __call__(self, *, carry, batch):
        batch_size, cells = carry.tokens.shape
        logits = torch.zeros(batch_size, cells, 6)
        # The frozen proposal confidently inserts color zero, which is wrong
        # for every valid target cell in this fixture.
        logits[..., 0] = 100.0
        logits[..., 5] = -100.0
        hidden = torch.arange(
            batch_size * (cells + 2) * 4,
            dtype=torch.float32,
        ).reshape(batch_size, cells + 2, 4)
        final = SimpleNamespace(
            recurrent_state=SimpleNamespace(decode_latent=hidden)
        )
        return final, {"logits": logits}


def test_backplay_collection_trains_only_visible_cells_and_marks_artifacts() -> None:
    labels = torch.tensor(
        [
            [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, IGNORE_LABEL_ID],
            [4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, IGNORE_LABEL_ID],
        ]
    )
    examples = collect_remedi_sft_examples(
        _BackplayFakeDrm(),
        {
            "labels": labels,
            "puzzle_identifiers": torch.tensor([10, 11]),
        },
        replacement_scale=0.1,
        generator=torch.Generator().manual_seed(20260810),
        timestep=0.25,
        artifact_source="lookback",
        lookback_step_size=0.25,
    )

    assert examples["artifact_count"].item() > 0
    assert examples["artifact"].sum() == examples["artifact_count"]
    assert not bool((examples["artifact"] & ~examples["visible"]).any())
    assert not bool((examples["loss_mask"] & examples["masked"]).any())
    assert torch.equal(examples["loss_mask"], examples["visible"])
    assert not bool(examples["correct"][examples["artifact"]].any())
    assert examples["hidden"].shape == (24, 4)


def test_backplay_launcher_is_matched_and_not_an_active_queue_waiter() -> None:
    source = Path("scripts/run_gh200_w2048_backplay_confidence.sh").read_text()
    assert "REMEDI_CONFIDENCE_TRAINING_COMPLETE" in source
    assert "--artifact-source lookback" in source
    assert "--lookback-step-size \"$DELTA\"" in source
    assert 'DRM_BACKPLAY_HEAD_STEPS:-500' in source
    assert 'DRM_BACKPLAY_PROMPT_BATCH:-16' in source
    assert 'DRM_BACKPLAY_HEAD_LR:-3e-4' in source
    assert "selection_uses_query_labels" in source
    assert "BACKPLAY_CONFIDENCE_PROMOTED" in source
    assert "BACKPLAY_CONFIDENCE_REJECTED" in source
    assert "tmux new-session" not in source
