import hashlib

import pytest
import torch

from scripts.average_model_checkpoints import average_state_dicts, build_soup


def test_average_state_dicts_preserves_dtype_and_checks_buffers():
    left = {"weight": torch.tensor([1.0, 3.0], dtype=torch.bfloat16), "count": torch.tensor(2)}
    right = {"weight": torch.tensor([3.0, 5.0], dtype=torch.bfloat16), "count": torch.tensor(2)}
    result = average_state_dicts([left, right], [0.5, 0.5])
    assert result["weight"].dtype == torch.bfloat16
    torch.testing.assert_close(result["weight"].float(), torch.tensor([2.0, 4.0]))
    assert result["count"].item() == 2
    right["count"] = torch.tensor(3)
    with pytest.raises(ValueError, match="non-floating"):
        average_state_dicts([left, right], [0.5, 0.5])


def test_build_soup_hash_guards_and_removes_optimizer(tmp_path):
    paths = []
    hashes = []
    for index, value in enumerate((1.0, 3.0)):
        path = tmp_path / f"step_{index}"
        torch.save(
            {
                "format_version": 2,
                "step": 50,
                "model_state_dict": {"weight": torch.tensor([value])},
                "optimizer_state_dicts": [{"large": torch.ones(4)}],
            },
            path,
        )
        paths.append(path)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = build_soup(paths, expected_sha256=hashes, weights=[0.5, 0.5])
    torch.testing.assert_close(result["model_state_dict"]["weight"], torch.tensor([2.0]))
    assert result["optimizer_state_dicts_removed"] is True
    assert "optimizer_state_dicts" not in result
    with pytest.raises(ValueError, match="SHA-256"):
        build_soup(paths, expected_sha256=["0" * 64, hashes[1]], weights=[0.5, 0.5])
