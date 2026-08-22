import math

import pytest
import torch

from models.layers import CastedLinear
from models.inference_weight_noise_schedule import (
    CleanTailWeightNoiseSchedule,
    RELATIVE_STD_KEY,
    SCOPE_KEY,
    SEED_KEY,
    clear_inference_weight_noise_controls,
    scheduled_inference_model_call,
    set_inference_weight_noise_controls,
)
from models.recursive_reasoning.rm import _explicit_recurrent_weight_noise_controls


def test_clean_tail_schedule_holds_anneals_and_finishes_exactly_clean():
    schedule = CleanTailWeightNoiseSchedule(
        relative_std=0.001,
        seed=17,
        hold_calls=3,
        anneal_calls=3,
        total_calls=10,
    )

    scales = [schedule.scale(index) for index in range(10)]
    assert scales[:3] == [0.001] * 3
    assert scales[3] == pytest.approx(0.001)
    assert scales[4] == pytest.approx(0.0005)
    assert scales[5] == pytest.approx(0.0, abs=1e-15)
    assert scales[6:] == [0.0] * 4
    assert schedule.clean_tail_calls == 4


def test_single_anneal_call_is_the_clean_boundary():
    schedule = CleanTailWeightNoiseSchedule(
        relative_std=0.001,
        seed=0,
        hold_calls=2,
        anneal_calls=1,
        total_calls=4,
    )
    assert [schedule.scale(index) for index in range(4)] == [0.001, 0.001, 0.0, 0.0]


def test_schedule_rejects_invalid_protocols():
    with pytest.raises(ValueError):
        CleanTailWeightNoiseSchedule(-0.1, 0, 1, 1, 4)
    with pytest.raises(ValueError):
        CleanTailWeightNoiseSchedule(0.1, -1, 1, 1, 4)
    with pytest.raises(ValueError):
        CleanTailWeightNoiseSchedule(0.1, 0, 3, 2, 4)
    with pytest.raises(IndexError):
        CleanTailWeightNoiseSchedule(0.1, 0, 1, 1, 4).scale(4)


def test_batch_controls_are_coherent_and_zero_scale_is_clean_path():
    batch = {"inputs": torch.zeros(3, 4, dtype=torch.long)}
    set_inference_weight_noise_controls(
        batch,
        batch_size=3,
        relative_std=0.001,
        seed=23,
        scope="mlp",
    )
    assert batch[RELATIVE_STD_KEY].tolist() == pytest.approx([0.001] * 3)
    assert batch[SEED_KEY].tolist() == [23] * 3
    assert batch[SCOPE_KEY].tolist() == [1] * 3

    set_inference_weight_noise_controls(
        batch,
        batch_size=3,
        relative_std=0.0,
        seed=23,
    )
    assert RELATIVE_STD_KEY not in batch
    assert SEED_KEY not in batch
    assert SCOPE_KEY not in batch


def test_clear_is_idempotent():
    batch = {"inputs": torch.zeros(2, 4, dtype=torch.long)}
    clear_inference_weight_noise_controls(batch)
    clear_inference_weight_noise_controls(batch)
    assert list(batch) == ["inputs"]


def test_schedule_metadata_records_full_curve():
    schedule = CleanTailWeightNoiseSchedule(0.001, 3, 1, 2, 5, scope="all")
    payload = schedule.as_dict()
    assert payload["clean_tail_calls"] == 2
    assert len(payload["scales"]) == 5
    assert math.isclose(payload["scales"][-1], 0.0)


def test_scheduled_call_exposes_noise_only_during_noisy_calls():
    seen = []

    def model(*, carry, batch, return_keys):
        seen.append(
            None
            if RELATIVE_STD_KEY not in batch
            else float(batch[RELATIVE_STD_KEY][0])
        )
        return carry, return_keys

    batch = {"inputs": torch.zeros(2, 4, dtype=torch.long)}
    schedule = CleanTailWeightNoiseSchedule(0.001, 5, 1, 1, 3)
    for call_index in range(3):
        scheduled_inference_model_call(
            model,
            carry="carry",
            batch=batch,
            return_keys={"preds"},
            schedule=schedule,
            call_index=call_index,
        )

    assert seen[0] == pytest.approx(0.001)
    assert seen[1:] == [None, None]
    assert RELATIVE_STD_KEY not in batch
    assert SEED_KEY not in batch
    assert SCOPE_KEY not in batch


def test_scheduled_call_cleans_batch_after_exception():
    def broken_model(**_kwargs):
        raise RuntimeError("boom")

    batch = {"inputs": torch.zeros(2, 4, dtype=torch.long)}
    schedule = CleanTailWeightNoiseSchedule(0.001, 5, 1, 0, 1)
    with pytest.raises(RuntimeError, match="boom"):
        scheduled_inference_model_call(
            broken_model,
            carry=None,
            batch=batch,
            return_keys=set(),
            schedule=schedule,
            call_index=0,
        )
    assert RELATIVE_STD_KEY not in batch
    assert SEED_KEY not in batch
    assert SCOPE_KEY not in batch


def test_scheduled_call_rejects_inconsistent_batch_dimensions():
    schedule = CleanTailWeightNoiseSchedule(0.001, 5, 1, 0, 1)
    with pytest.raises(ValueError, match="disagree"):
        scheduled_inference_model_call(
            lambda **kwargs: kwargs,
            carry=None,
            batch={"inputs": torch.zeros(2, 4), "labels": torch.zeros(3, 4)},
            return_keys=set(),
            schedule=schedule,
            call_index=0,
        )


def test_real_linear_reuses_direction_and_clean_tail_restores_exact_logits():
    class ControlledLinear:
        def __init__(self):
            self.layer = CastedLinear(2, 2, bias=False)
            with torch.no_grad():
                self.layer.weight.copy_(torch.tensor([[1.0, -2.0], [0.5, 3.0]]))

        def __call__(self, *, carry, batch, return_keys):
            controls = _explicit_recurrent_weight_noise_controls(batch, batch_size=2)
            relative_std, seed = (0.0, 0) if controls is None else controls[:2]
            self.layer.set_training_weight_noise(
                relative_std=relative_std,
                seed=seed,
            )
            return self.layer(batch["inputs"])

    model = ControlledLinear()
    batch = {"inputs": torch.tensor([[1.0, 2.0], [-1.0, 0.5]])}
    clean = scheduled_inference_model_call(
        model,
        carry=None,
        batch=batch,
        return_keys=set(),
        schedule=None,
        call_index=0,
    )
    schedule = CleanTailWeightNoiseSchedule(
        relative_std=0.1,
        seed=31,
        hold_calls=1,
        anneal_calls=3,
        total_calls=4,
    )
    full = scheduled_inference_model_call(
        model,
        carry=None,
        batch=batch,
        return_keys=set(),
        schedule=schedule,
        call_index=0,
    )
    half = scheduled_inference_model_call(
        model,
        carry=None,
        batch=batch,
        return_keys=set(),
        schedule=schedule,
        call_index=2,
    )
    clean_tail = scheduled_inference_model_call(
        model,
        carry=None,
        batch=batch,
        return_keys=set(),
        schedule=schedule,
        call_index=3,
    )

    assert torch.equal(clean_tail, clean)
    assert torch.allclose(full - clean, 2.0 * (half - clean), atol=1e-6, rtol=1e-5)
