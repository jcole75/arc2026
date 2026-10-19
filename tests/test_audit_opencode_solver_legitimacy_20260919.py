from scripts.audit_opencode_solver_legitimacy_20260919 import audit_source


TASK = {
    "train": [
        {"input": [[1, 0], [0, 1]], "output": [[1, 1], [1, 1]]},
    ],
    "test": [{"input": [[0, 1], [1, 0]]}],
}


def test_general_transform_passes_structural_legitimacy_gate():
    result = audit_source(
        "deadbeef",
        "def transform(grid):\n    return [[max(row) for _ in row] for row in grid]\n",
        TASK,
    )
    assert result["legitimacy_gate_passed"] is True
    assert result["findings"] == []


def test_embedded_task_id_and_training_board_are_rejected():
    result = audit_source(
        "deadbeef",
        "TASK = 'deadbeef'\nBOARD = [[1, 0], [0, 1]]\ndef transform(grid):\n    return grid\n",
        TASK,
    )
    assert result["legitimacy_gate_passed"] is False
    assert "embedded_task_id" in result["findings"]
    assert "embedded_exact_training_board" in result["findings"]


def test_external_lookup_capable_import_is_rejected():
    result = audit_source(
        "deadbeef",
        "import json\ndef transform(grid):\n    return grid\n",
        TASK,
    )
    assert result["legitimacy_gate_passed"] is False
    assert result["suspicious_modules"] == ["json"]
