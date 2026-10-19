"""CPU-only compatibility checks for the standalone ordinary DRM port.

These tests intentionally use the real W1280/W2048 files when they are
available.  They never read the ARC test solutions and never allocate CUDA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from drm_model import DRMConfig, DRMModel, _stablemax_cross_entropy, load_state_dict_metadata


ROOT = Path(__file__).resolve().parents[2]
W1280 = Path("/media/jcole75/8T/arc2026-models/drm/w1280_step1600000_20260815/step_1600000")
W2048 = Path("/media/jcole75/8T/arc2026-models/drm/w2048_standard_continuation_step1800k_20260814/step_1800000")


@pytest.mark.parametrize("checkpoint, expected_key_count, expected_width", [(W1280, 27, 1280), (W2048, 29, 2048)])
def test_real_checkpoint_meta_mmap_shapes(checkpoint: Path, expected_key_count: int, expected_width: int) -> None:
    if not checkpoint.is_file():
        pytest.skip(f"real checkpoint is unavailable: {checkpoint}")
    metadata = load_state_dict_metadata(checkpoint)
    assert len(metadata["keys"]) == expected_key_count
    assert metadata["shapes"]["embed_tokens.embedding_weight"] == (13, expected_width)
    assert metadata["shapes"]["recurrent_block.layers.0.self_attn.qkv_proj.weight"] == (
        3 * expected_width,
        expected_width,
    )
    if expected_width == 2048:
        assert "support_edit_logit_prior.gate_weight" in metadata["keys"]
    else:
        assert "support_edit_logit_prior.gate_weight" not in metadata["keys"]


@pytest.mark.parametrize("checkpoint, expected_width", [(W1280, 1280), (W2048, 2048)])
def test_real_checkpoint_strict_port_load(checkpoint: Path, expected_width: int) -> None:
    if not checkpoint.is_file():
        pytest.skip(f"real checkpoint is unavailable: {checkpoint}")
    model = DRMModel.from_checkpoint(checkpoint)
    metadata = load_state_dict_metadata(checkpoint)
    assert model.config.hidden_size == expected_width
    assert set(model.state_dict()) == set(metadata["keys"])
    assert all(tuple(value.shape) == metadata["shapes"][key] for key, value in model.state_dict().items())
    assert model.support_edit_logit_prior is None if expected_width == 1280 else model.support_edit_logit_prior is not None


def _source_config(
    width: int,
    *,
    seq_len: int = 900,
    num_heads: int | None = None,
    halt_loss_backprop_to_backbone: bool = False,
    elastic_recurrence_depths: tuple[int, ...] = (),
    elastic_recurrence_schedule: tuple[int, ...] = (),
) -> dict:
    return dict(
        batch_size=1,
        seq_len=seq_len,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=3,
        L_cycles=4,
        H_layers=0,
        L_layers=2,
        hidden_size=width,
        expansion=4,
        num_heads=num_heads or (20 if width == 1280 else 32),
        pos_encodings="rope",
        halt_max_steps=16,
        halt_exploration_prob=0.1,
        support_context=True,
        support_encoder_type="conv",
        support_encoder_channels=64,
        support_pooling="mean",
        puzzle_emb_ndim=0,
        puzzle_emb_len=16,
        forward_dtype="bfloat16",
        no_ACT_continue=True,
        discrete_diffusion_init=True,
        diffusion_num_training_steps=1000,
        diffusion_num_inference_steps=16,
        diffusion_schedule="cosine",
        diffusion_noise_type="uniform",
        halt_loss_backprop_to_backbone=halt_loss_backprop_to_backbone,
        elastic_recurrence_depths=elastic_recurrence_depths,
        elastic_recurrence_schedule=elastic_recurrence_schedule,
    )


def test_support_conditioning_and_recurrent_forward_match_source() -> None:
    """Compare the active support and C4 recurrence path with ``rm.py``."""
    source_root = ROOT / "drm" / "DenoisingRecursionModels"
    sys.path.insert(0, str(source_root))
    try:
        from models.losses import stablemax_cross_entropy
        from models.recursive_reasoning.rm import RecursiveReasoningModel

        torch.manual_seed(123)
        tiny = DRMConfig(hidden_size=64, num_heads=1, seq_len=9)
        standalone = DRMModel(config=tiny).train()
        source = RecursiveReasoningModel(_source_config(64, seq_len=9, num_heads=1)).train()
        source.load_state_dict({f"core.{key}": value for key, value in standalone.state_dict().items()}, strict=True)

        batch = {
            "inputs": torch.randint(0, 13, (1, 9)),
            "labels": torch.randint(0, 13, (1, 9)),
            "support_inputs": torch.randint(0, 13, (1, 2, 9)),
            "support_labels": torch.randint(0, 13, (1, 2, 9)),
            "support_mask": torch.tensor([[True, True]]),
        }
        # Replayed diffusion controls make the comparison independent of
        # scheduler/RNG details and exercise the actual denoising state path.
        batch["drm_training_initial_tokens"] = torch.randint(0, 13, (1, 9))
        batch["drm_training_initial_timesteps"] = torch.tensor([413])
        batch["drm_training_initial_mask"] = torch.rand(1, 9) < 0.4

        with torch.no_grad():
            standalone_prefix = standalone._prefix(batch)
            source_prefix = source.core.encode_task(batch)
            torch.testing.assert_close(standalone_prefix, source_prefix, rtol=0, atol=0)

            standalone_input = standalone._embed(batch["inputs"], standalone_prefix, labels=False)
            source_input = source.core._embed_inputs(batch["inputs"], source_prefix)
            torch.testing.assert_close(standalone_input, source_input, rtol=0, atol=0)

            standalone_state, _ = standalone._diffusion_state(batch, standalone_prefix)
            source_state = source.core.diffusion_state(batch, source_prefix)
            torch.testing.assert_close(standalone_state, source_state.decode_latent, rtol=0, atol=0)

            # Compare the complete warm-up plus gradient recurrence and the
            # source ACT token+halt objective on this tiny 3x3 configuration.
            standalone_scratch = standalone.scratchpad_init.expand_as(standalone_state).clone()
            standalone_decode, _ = standalone._recur(standalone_state, standalone_scratch, standalone_input)
            _, source_logits, source_q, _ = source.core(source_state, batch, source_prefix)
            standalone_logits = standalone._logits(standalone_decode, batch, standalone.config.puzzle_emb_len)
            torch.testing.assert_close(standalone_logits, source_logits, rtol=0, atol=0)

            valid = batch["labels"] != -100
            per_example = _stablemax_cross_entropy(standalone_logits, batch["labels"], valid).sum(-1) / valid.sum(-1).clamp_min(1)
            q_halt = standalone.q_head(standalone_decode[:, 0]).to(torch.float32)[:, 0]
            sequence_correct = ((standalone_logits.argmax(-1) == batch["labels"]) | ~valid).all(-1)
            standalone_loss = (per_example + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(q_halt, sequence_correct.to(q_halt.dtype), reduction="none")).mean()
            source_token_loss = stablemax_cross_entropy(source_logits, batch["labels"], valid_mask=valid).sum(-1) / valid.sum(-1).clamp_min(1)
            source_q_loss = torch.nn.functional.binary_cross_entropy_with_logits(source_q[0], sequence_correct.to(source_q[0].dtype), reduction="none")
            source_loss = (source_token_loss + 0.5 * source_q_loss).mean()
            torch.testing.assert_close(standalone_loss, source_loss, rtol=0, atol=0)
            torch.testing.assert_close(standalone.train_batch(batch), source_loss, rtol=0, atol=0)
    finally:
        sys.path.remove(str(source_root))


def test_drm_inference_rollout_matches_source() -> None:
    """Compare every ordinary C4 denoising boundary with ``rm.py``.

    This exercises the state that a checkpoint uses at inference: a frozen
    support prefix, persistent scratchpad, linear reverse-time remasking, and
    the final halt score.  A single recurrent call would miss errors in the
    carry update between denoising steps.
    """
    source_root = ROOT / "drm" / "DenoisingRecursionModels"
    sys.path.insert(0, str(source_root))
    try:
        from models.losses import stablemax_cross_entropy
        from models.recursive_reasoning.rm import RecursiveReasoningModel

        torch.manual_seed(123)
        tiny = DRMConfig(hidden_size=64, num_heads=1, seq_len=9)
        standalone = DRMModel(config=tiny).eval()
        source = RecursiveReasoningModel(_source_config(64, seq_len=9, num_heads=1)).eval()
        source.load_state_dict({f"core.{key}": value for key, value in standalone.state_dict().items()}, strict=True)

        batch = {
            "inputs": torch.randint(0, 13, (1, 9)),
            "labels": torch.randint(0, 13, (1, 9)),
            "support_inputs": torch.randint(0, 13, (1, 2, 9)),
            "support_labels": torch.randint(0, 13, (1, 2, 9)),
            "support_mask": torch.tensor([[True, True]]),
        }

        with torch.no_grad():
            source_carry = source.initial_carry(batch)
            source_prefix = source.get_drm_eval_puzzle_prefix(source_carry)
            standalone_prefix = standalone._prefix(batch)
            standalone_input = standalone._embed(batch["inputs"], standalone_prefix, labels=False)
            standalone_scratch = standalone.scratchpad_init.expand(1, 25, 64).clone()
            current = torch.full_like(batch["inputs"], 12)

            for step, timestep in enumerate(source.get_drm_inference_timesteps()):
                source_carry, source_outputs = source(source_carry, batch)
                standalone_decode, standalone_scratch = standalone._recur(
                    standalone._embed(current, standalone_prefix, labels=True),
                    standalone_scratch,
                    standalone_input,
                )
                standalone_logits = standalone._logits(
                    standalone_decode,
                    batch,
                    standalone.config.puzzle_emb_len,
                )
                torch.testing.assert_close(
                    standalone_logits,
                    source_outputs["logits"],
                    rtol=0,
                    atol=0,
                )
                standalone_q = standalone.q_head(standalone_decode[:, 0]).to(torch.float32)[:, 0]
                torch.testing.assert_close(
                    standalone_q,
                    source_outputs["q_halt_logits"],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    standalone_decode,
                    source_carry.recurrent_state.decode_latent,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    standalone_scratch,
                    source_carry.recurrent_state.scratchpad_latent,
                    rtol=0,
                    atol=0,
                )

                # Match the random draw used by the historical boundary
                # update without relying on global RNG call ordering.
                torch.manual_seed(900 + step)
                source_carry, source_grid = source.update_drm_eval_carry(
                    carry=source_carry,
                    preds={
                        "preds": source_outputs["logits"].argmax(dim=-1),
                        "logits": source_outputs["logits"],
                    },
                    timestep=timestep,
                    mask_token_id=12,
                    puzzle_prefix=source_prefix,
                    return_grid_tokens=True,
                )
                torch.manual_seed(900 + step)
                predictions = standalone_logits.argmax(dim=-1)
                noise = torch.rand_like(predictions, dtype=torch.float32)
                current = torch.where(
                    noise < float(timestep) / standalone.config.diffusion_train_steps,
                    torch.full_like(predictions, 12),
                    predictions,
                )
                torch.testing.assert_close(source_grid, current, rtol=0, atol=0)
    finally:
        sys.path.remove(str(source_root))


@pytest.mark.parametrize("halt_loss_backprop_to_backbone", [False, True])
def test_train_gradients_match_source(halt_loss_backprop_to_backbone: bool) -> None:
    """Check that the scalar TTT objective produces the same CPU gradients."""
    source_root = ROOT / "drm" / "DenoisingRecursionModels"
    sys.path.insert(0, str(source_root))
    try:
        from models.losses import stablemax_cross_entropy
        from models.recursive_reasoning.rm import RecursiveReasoningModel

        torch.manual_seed(321)
        standalone = DRMModel(
            config=DRMConfig(
                hidden_size=64,
                num_heads=1,
                seq_len=9,
                halt_loss_backprop_to_backbone=halt_loss_backprop_to_backbone,
            )
        ).train()
        with torch.no_grad():
            # The production checkpoint's q head is nonzero.  Randomize this
            # tiny test head so the detached and attached modes both exercise
            # their actual gradient paths.
            standalone.q_head.weight.normal_(0.0, 0.1)
            standalone.q_head.bias.normal_(0.0, 0.1)
        source = RecursiveReasoningModel(
            _source_config(
                64,
                seq_len=9,
                num_heads=1,
                halt_loss_backprop_to_backbone=halt_loss_backprop_to_backbone,
            )
        ).train()
        source.load_state_dict({f"core.{key}": value for key, value in standalone.state_dict().items()}, strict=True)
        batch = {
            "inputs": torch.randint(0, 13, (2, 9)),
            "labels": torch.randint(0, 13, (2, 9)),
            "support_inputs": torch.randint(0, 13, (2, 2, 9)),
            "support_labels": torch.randint(0, 13, (2, 2, 9)),
            "support_mask": torch.tensor([[True, True], [True, False]]),
            "drm_training_initial_tokens": torch.randint(0, 13, (2, 9)),
            "drm_training_initial_timesteps": torch.tensor([413, 701]),
            "drm_training_initial_mask": torch.rand(2, 9) < 0.4,
        }

        source_carry = source.initial_carry(batch)
        source_carry, source_loss_unused, source_q, _ = source.core(
            source_carry.recurrent_state,
            batch,
            source_carry.task_prefix,
        )
        source_logits = source_loss_unused
        valid = batch["labels"] != -100
        source_pred = source_logits.argmax(dim=-1)
        source_correct = ((source_pred == batch["labels"]) | ~valid).all(dim=-1)
        source_lm = stablemax_cross_entropy(
            source_logits,
            batch["labels"],
            valid_mask=valid,
        ).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
        source_q_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            source_q[0], source_correct.to(source_q[0].dtype), reduction="none"
        )
        source_loss = (source_lm + 0.5 * source_q_loss).mean()
        source_loss.backward()

        standalone_loss = standalone.train_batch(batch)
        standalone_loss.backward()

        source_parameters = dict(source.core.named_parameters())
        for name, parameter in standalone.named_parameters():
            source_parameter = source_parameters[name]
            if parameter.grad is None or source_parameter.grad is None:
                assert parameter.grad is None and source_parameter.grad is None, name
            else:
                torch.testing.assert_close(parameter.grad, source_parameter.grad, rtol=0, atol=0)
    finally:
        sys.path.remove(str(source_root))


def test_elastic_training_depth_matches_source() -> None:
    """The optional elastic TTT schedule changes training depth only."""
    source_root = ROOT / "drm" / "DenoisingRecursionModels"
    sys.path.insert(0, str(source_root))
    try:
        from models.losses import stablemax_cross_entropy
        from models.recursive_reasoning.rm import RecursiveReasoningModel

        depths = (2, 3, 4, 5, 6)
        schedule = (4, 2, 4, 3, 4, 5, 4, 6, 4, 4)
        torch.manual_seed(654)
        standalone = DRMModel(
            config=DRMConfig(
                hidden_size=64,
                num_heads=1,
                seq_len=9,
                elastic_recurrence_depths=depths,
                elastic_recurrence_schedule=schedule,
            )
        ).train()
        source = RecursiveReasoningModel(
            _source_config(
                64,
                seq_len=9,
                num_heads=1,
                elastic_recurrence_depths=depths,
                elastic_recurrence_schedule=schedule,
            )
        ).train()
        source.load_state_dict({f"core.{key}": value for key, value in standalone.state_dict().items()}, strict=True)
        batch = {
            "inputs": torch.randint(0, 13, (1, 9)),
            "labels": torch.randint(0, 13, (1, 9)),
            "support_inputs": torch.randint(0, 13, (1, 2, 9)),
            "support_labels": torch.randint(0, 13, (1, 2, 9)),
            "support_mask": torch.tensor([[True, True]]),
            "drm_training_initial_tokens": torch.randint(0, 13, (1, 9)),
            "drm_training_initial_timesteps": torch.tensor([413]),
            "drm_training_initial_mask": torch.rand(1, 9) < 0.4,
            "elastic_recurrence_depth": torch.tensor([6]),
            "elastic_recurrence_train_step": torch.tensor([8]),
        }
        with torch.no_grad():
            standalone_prefix = standalone._prefix(batch)
            standalone_input = standalone._embed(batch["inputs"], standalone_prefix, labels=False)
            standalone_state, _ = standalone._diffusion_state(batch, standalone_prefix)
            standalone_decode, _ = standalone._recur(
                standalone_state,
                standalone.scratchpad_init.expand_as(standalone_state).clone(),
                standalone_input,
                grad_cycles=6,
            )
            standalone_logits = standalone._logits(standalone_decode, batch, standalone.config.puzzle_emb_len)
            source_prefix = source.core.encode_task(batch)
            source_state = source.core.diffusion_state(batch, source_prefix)
            _, source_logits, source_q, _ = source.core(source_state, batch, source_prefix)
            torch.testing.assert_close(standalone_logits, source_logits, rtol=0, atol=0)
            valid = batch["labels"] != -100
            source_pred = source_logits.argmax(dim=-1)
            source_correct = ((source_pred == batch["labels"]) | ~valid).all(dim=-1)
            source_lm = stablemax_cross_entropy(
                source_logits,
                batch["labels"],
                valid_mask=valid,
            ).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
            source_q_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                source_q[0], source_correct.to(source_q[0].dtype), reduction="none"
            )
            source_loss = (source_lm + 0.5 * source_q_loss).mean()
            torch.testing.assert_close(
                standalone.train_batch(batch),
                source_loss,
                rtol=0,
                atol=0,
            )
    finally:
        sys.path.remove(str(source_root))
