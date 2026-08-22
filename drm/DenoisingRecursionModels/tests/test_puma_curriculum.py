import torch

from models.puma_curriculum import (
    ProgressiveUnmaskingBuffer,
    initialize_progressive_unmasking_state,
    nearest_mask_schedule_timestep,
    progressive_teacher_forced_step,
)


def _logits(confidences: list[list[float]], vocab_size: int = 4) -> torch.Tensor:
    """Build logits whose clean-token maximum follows the requested ordering."""

    rows = []
    for row in confidences:
        cells = []
        for value in row:
            cells.append([0.0, float(value), -1.0, -5.0])
        rows.append(cells)
    return torch.tensor(rows, dtype=torch.float32)


def test_initial_state_masks_only_valid_positions() -> None:
    clean = torch.tensor([[1, 2, 0, 0]])
    valid = torch.tensor([[True, True, False, False]])
    tokens, mask = initialize_progressive_unmasking_state(
        clean, valid, mask_token_id=3
    )
    assert tokens.tolist() == [[3, 3, 0, 0]]
    assert torch.equal(mask, valid)


def test_selection_is_independent_of_hidden_clean_values() -> None:
    valid = torch.ones((1, 4), dtype=torch.bool)
    clean_a = torch.tensor([[0, 1, 2, 1]])
    clean_b = torch.tensor([[2, 0, 1, 2]])
    state, mask = initialize_progressive_unmasking_state(
        clean_a, valid, mask_token_id=3
    )
    logits = _logits([[0.2, 2.0, 0.5, 1.0]])
    a = progressive_teacher_forced_step(
        logits,
        clean_a,
        state,
        mask,
        valid,
        mask_token_id=3,
        reveals_per_step=2,
    )
    b = progressive_teacher_forced_step(
        logits,
        clean_b,
        state,
        mask,
        valid,
        mask_token_id=3,
        reveals_per_step=2,
    )
    assert a.revealed.tolist() == [[False, True, False, True]]
    assert torch.equal(a.revealed, b.revealed)
    assert a.tokens.tolist() == [[3, 1, 3, 1]]
    assert b.tokens.tolist() == [[3, 0, 3, 2]]


def test_threshold_fast_forwards_beyond_minimum_quota() -> None:
    clean = torch.tensor([[0, 1, 2, 1]])
    valid = torch.ones_like(clean, dtype=torch.bool)
    state, mask = initialize_progressive_unmasking_state(
        clean, valid, mask_token_id=3
    )
    logits = _logits([[0.1, 5.0, 4.0, 3.0]])
    result = progressive_teacher_forced_step(
        logits,
        clean,
        state,
        mask,
        valid,
        mask_token_id=3,
        reveals_per_step=1,
        confidence_threshold=0.9,
    )
    assert result.revealed.sum().item() == 3
    assert result.revealed.tolist() == [[False, True, True, True]]
    assert torch.allclose(result.remaining_mask_fraction, torch.tensor([0.25]))


def test_complete_rows_and_invalid_positions_remain_unchanged() -> None:
    clean = torch.tensor([[2, 1, 0], [1, 2, 0]])
    valid = torch.tensor([[True, True, False], [True, True, False]])
    current = torch.tensor([[2, 1, 0], [3, 3, 0]])
    mask = torch.tensor([[False, False, False], [True, True, False]])
    result = progressive_teacher_forced_step(
        _logits([[5.0, 4.0, 100.0], [1.0, 2.0, 100.0]]),
        clean,
        current,
        mask,
        valid,
        mask_token_id=3,
        reveals_per_step=1,
    )
    assert result.tokens[0].tolist() == [2, 1, 0]
    assert not result.revealed[0].any()
    assert result.revealed[1].tolist() == [False, True, False]
    assert result.tokens[1].tolist() == [3, 2, 0]


def test_mask_token_is_not_a_confidence_candidate() -> None:
    clean = torch.tensor([[1, 2]])
    valid = torch.ones_like(clean, dtype=torch.bool)
    current, mask = initialize_progressive_unmasking_state(
        clean, valid, mask_token_id=3
    )
    logits = torch.tensor([[[0.0, 2.0, 0.0, 100.0], [0.0, 3.0, 0.0, -5.0]]])
    result = progressive_teacher_forced_step(
        logits,
        clean,
        current,
        mask,
        valid,
        mask_token_id=3,
        reveals_per_step=1,
    )
    assert result.revealed.tolist() == [[False, True]]


def test_nearest_mask_schedule_timestep() -> None:
    fractions = torch.tensor([1.0, 0.76, 0.1, 0.0])
    ratios = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    assert nearest_mask_schedule_timestep(fractions, ratios).tolist() == [4, 3, 0, 0]


def test_invalid_inputs_fail_closed() -> None:
    clean = torch.tensor([[1, 2]])
    valid = torch.ones_like(clean, dtype=torch.bool)
    current = torch.tensor([[3, 3]])
    bad_mask = torch.tensor([[True, False]])
    current[0, 1] = 3
    try:
        progressive_teacher_forced_step(
            _logits([[1.0, 2.0]]),
            clean,
            current,
            bad_mask,
            valid,
            mask_token_id=3,
            reveals_per_step=0,
        )
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("zero reveal quota should fail")


def _batch(offset: int) -> dict[str, torch.Tensor]:
    return {
        "inputs": torch.tensor([[offset, 0], [offset + 1, 0]]),
        "labels": torch.tensor([[1, 2], [2, 1]]),
        "puzzle_identifiers": torch.tensor([offset, offset + 1]),
        "constant": torch.tensor(12),
    }


def test_streaming_buffer_holds_online_example_until_chain_completion() -> None:
    buffer = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    ratios = torch.tensor([0.0, 0.5, 1.0])
    first = buffer.prepare_batch(_batch(10), schedule_mask_ratios=ratios)
    assert first["inputs"].tolist() == [[10, 0], [11, 0]]
    assert first["drm_training_initial_timesteps"].tolist() == [2, 2]
    buffer.advance(_logits([[2.0, 1.0], [1.0, 2.0]]))

    held = buffer.prepare_batch(_batch(20), schedule_mask_ratios=ratios)
    assert held["inputs"].tolist() == [[10, 0], [11, 0]]
    assert held["drm_training_initial_timesteps"].tolist() == [1, 1]
    assert not buffer.last_refreshed.any()
    buffer.advance(_logits([[2.0, 1.0], [1.0, 2.0]]))

    refreshed = buffer.prepare_batch(_batch(30), schedule_mask_ratios=ratios)
    assert refreshed["inputs"].tolist() == [[30, 0], [31, 0]]
    assert buffer.last_refreshed.tolist() == [True, True]
    assert buffer.stage.tolist() == [0, 0]


def test_streaming_buffer_refreshes_rows_independently() -> None:
    buffer = ProgressiveUnmaskingBuffer(
        mask_token_id=3,
        reveals_per_step=1,
        confidence_threshold=0.9,
    )
    ratios = torch.tensor([0.0, 0.5, 1.0])
    buffer.prepare_batch(_batch(10), schedule_mask_ratios=ratios)
    # Row zero fast-forwards both cells; row one reveals only its top cell.
    buffer.advance(_logits([[6.0, 5.0], [2.0, 0.0]]))
    mixed = buffer.prepare_batch(_batch(20), schedule_mask_ratios=ratios)
    assert mixed["inputs"].tolist() == [[20, 0], [11, 0]]
    assert buffer.last_refreshed.tolist() == [True, False]
    assert buffer.stage.tolist() == [0, 1]


def test_streaming_buffer_state_round_trip_preserves_next_transition() -> None:
    ratios = torch.tensor([0.0, 0.5, 1.0])
    original = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    original.prepare_batch(_batch(10), schedule_mask_ratios=ratios)
    original.advance(_logits([[2.0, 1.0], [1.0, 2.0]]))
    payload = original.state_dict()

    restored = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    restored.load_state_dict(payload, device="cpu")
    original_prepared = original.prepare_batch(
        _batch(20), schedule_mask_ratios=ratios
    )
    restored_prepared = restored.prepare_batch(
        _batch(20), schedule_mask_ratios=ratios
    )
    for key in original_prepared:
        assert torch.equal(original_prepared[key], restored_prepared[key])
    logits = _logits([[0.0, 3.0], [3.0, 0.0]])
    original_step = original.advance(logits)
    restored_step = restored.advance(logits)
    assert torch.equal(original_step.tokens, restored_step.tokens)
    assert torch.equal(original_step.masked, restored_step.masked)
    assert torch.equal(original.stage, restored.stage)


def test_uninitialized_streaming_buffer_round_trip() -> None:
    original = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    payload = original.state_dict()
    assert payload["initialized"] is False
    restored = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    restored.load_state_dict(payload, device="cpu")
    prepared = restored.prepare_batch(
        _batch(40), schedule_mask_ratios=torch.tensor([0.0, 0.5, 1.0])
    )
    assert prepared["inputs"].tolist() == [[40, 0], [41, 0]]
