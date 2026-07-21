import torch

from models.grid_features.basic_structure_auxiliary import (
    TargetIndependentBasicStructure,
    basic_structure_loss,
    basic_structure_targets,
)


def _encoded_grid(grid: list[list[int]], row: int = 0, column: int = 0) -> torch.Tensor:
    canvas = torch.zeros(30, 30, dtype=torch.long)
    values = torch.tensor(grid, dtype=torch.long) + 2
    height, width = values.shape
    canvas[row : row + height, column : column + width] = values
    if row + height < 30:
        canvas[row + height, column : column + width] = 1
    if column + width < 30:
        canvas[row : row + height, column + width] = 1
    return canvas.flatten()


def test_basic_structure_targets_cover_dimensions_palette_and_edits() -> None:
    inputs = _encoded_grid([[0, 1], [1, 0]], row=2, column=3).unsqueeze(0)
    labels = _encoded_grid([[0, 2], [1, 0]], row=2, column=3).unsqueeze(0)

    targets = basic_structure_targets(inputs, labels)

    assert targets["output_height"].tolist() == [2]
    assert targets["output_width"].tolist() == [2]
    assert targets["num_colors"].tolist() == [3]
    assert targets["same_size"].tolist() == [True]
    assert targets["aligned_edits_available"].tolist() == [True]
    assert int(targets["change_mask"].sum()) == 1
    assert torch.isclose(targets["color_mass"].sum(), torch.tensor(1.0))
    assert torch.isclose(targets["transition_matrix"].sum(), torch.tensor(1.0))


def test_basic_structure_predictor_is_label_independent() -> None:
    torch.manual_seed(1)
    predictor = TargetIndependentBasicStructure(
        vocab_size=13,
        task_dim=16,
        channels=16,
        num_blocks=1,
    )
    inputs = torch.stack(
        [_encoded_grid([[0, 1], [1, 0]]), _encoded_grid([[2, 2]])]
    )
    task_vector = torch.randn(2, 16)

    first = predictor(inputs, task_vector)
    randomized_labels = torch.randint(0, 13, inputs.shape)
    second = predictor(inputs, task_vector)

    assert randomized_labels.shape == inputs.shape
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key], second[key])


def test_basic_structure_loss_backpropagates_and_is_finite() -> None:
    torch.manual_seed(2)
    predictor = TargetIndependentBasicStructure(
        vocab_size=13,
        task_dim=16,
        channels=16,
        num_blocks=1,
    )
    inputs = torch.stack(
        [_encoded_grid([[0, 1], [1, 0]]), _encoded_grid([[2, 2]])]
    )
    labels = torch.stack(
        [_encoded_grid([[0, 2], [1, 0]]), _encoded_grid([[2, 3]])]
    )
    predictions = predictor(inputs, torch.randn(2, 16))

    loss, diagnostics = basic_structure_loss(predictions, inputs, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert "structure_dimension_accuracy" in diagnostics
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad)
        for parameter in predictor.parameters()
    )
