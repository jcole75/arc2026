import pytest
import torch

from scripts.average_selective_checkpoints import average_selective_states


def test_average_selective_states_averages_allowed_and_restores_frozen() -> None:
    source = {"router.weight": torch.tensor([0.0]), "body.weight": torch.tensor([3.0])}
    first = {"router.weight": torch.tensor([2.0]), "body.weight": torch.tensor([3.0])}
    second = {"router.weight": torch.tensor([4.0]), "body.weight": torch.tensor([3.0])}

    output, audit = average_selective_states(source, [first, second], ["router"])

    assert torch.equal(output["router.weight"], torch.tensor([3.0]))
    assert torch.equal(output["body.weight"], source["body.weight"])
    assert audit["averaged_tensors"] == ["router.weight"]
    assert audit["candidate_delta_norms"] == pytest.approx([2.0, 4.0])
    assert audit["candidate_delta_cosines"][0][1] == pytest.approx(1.0)


def test_average_selective_states_rejects_changed_frozen_tensor() -> None:
    source = {"router.weight": torch.tensor([0.0]), "body.weight": torch.tensor([3.0])}
    first = {"router.weight": torch.tensor([2.0]), "body.weight": torch.tensor([3.0])}
    second = {"router.weight": torch.tensor([4.0]), "body.weight": torch.tensor([2.0])}

    with pytest.raises(ValueError, match="changed frozen tensor body.weight"):
        average_selective_states(source, [first, second], ["router"])
