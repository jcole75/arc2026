from __future__ import annotations

import json
from pathlib import Path

from scripts import eval_prime_agent_arc2 as prime
from scripts import eval_qwen38_27b_code_harness as harness

from src.modules.opencode_arc_runner import landlock_abi_version


def test_prepare_prime_workspace_removes_host_and_opencode_residue(tmp_path: Path) -> None:
    task = {
        "train": [
            {"input": [[1, 0]], "output": [[0, 1]]},
            {"input": [[2, 0]], "output": [[0, 2]]},
        ],
        "test": [{"input": [[3, 0]]}],
    }
    harness.seed_code_workspace(
        task,
        0,
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="local-model",
    )

    evidence = prime.prepare_prime_workspace(tmp_path)

    assert evidence["label_free"] is True
    assert not (tmp_path / "opencode.json").exists()
    assert str(prime.ROOT.resolve()) not in (tmp_path / "tests.py").read_text()
    assert "/opt/arc-runtime" in (tmp_path / "tests.py").read_text()
    assert set(json.loads((tmp_path / "arc_data.json").read_text())) == {
        "train",
        "test_input",
    }


def _seed_identity_workspace(path: Path) -> None:
    task = {
        "train": [{"input": [[1, 0]], "output": [[1, 0]]}],
        "test": [{"input": [[2, 0]]}],
    }
    harness.seed_code_workspace(
        task,
        0,
        path,
        base_url="http://127.0.0.1:8085",
        model_id="local-model",
    )
    prime.prepare_prime_workspace(path)


def test_sandboxed_solver_verifier_returns_valid_candidate(tmp_path: Path) -> None:
    if landlock_abi_version() < 1:
        return
    _seed_identity_workspace(tmp_path)
    (tmp_path / "solver.py").write_text("def transform(grid):\n    return grid\n")

    result = prime.execute_prime_solver_sandboxed(tmp_path)

    assert result["training_ok"] is True
    assert result["attempt_1"] == [[2, 0]]
    assert result["network_allowed"] is False


def test_sandboxed_solver_verifier_denies_sibling_secret(tmp_path: Path) -> None:
    if landlock_abi_version() < 1:
        return
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("host secret")
    _seed_identity_workspace(scratch)
    (scratch / "solver.py").write_text(
        "def transform(grid):\n"
        f"    open({str(secret)!r}).read()\n"
        "    return grid\n"
    )

    result = prime.execute_prime_solver_sandboxed(scratch)

    assert result["training_ok"] is False
    assert result["attempt_1"] is None
    assert "Permission denied" in result["error"]
