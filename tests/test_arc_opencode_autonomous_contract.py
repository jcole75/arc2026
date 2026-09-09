from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from arc_opencode_autonomous_contract import (  # noqa: E402
    AUTONOMOUS_ARTIFACT_CONTRACT,
    AutonomousContractError,
    EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM,
    EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
    EARLY_RUNNABLE_HYPOTHESIS_SHA256,
    add_autonomous_instruction_reference,
    append_autonomous_artifact_contract,
    apply_autonomous_artifact_contract,
    effective_autonomous_artifact_contract,
    write_autonomous_artifact_config,
)


def test_appends_existing_build_prompt_and_preserves_every_other_field() -> None:
    original = {
        "$schema": "https://opencode.ai/config.json",
        "model": "llama.cpp/synthetic",
        "provider": {"llama.cpp": {"options": {"baseURL": "http://127.0.0.1:1/v1"}}},
        "agent": {
            "build": {
                "model": "llama.cpp/synthetic",
                "variant": "xhigh",
                "prompt": "Existing build instructions.\nKeep this line exactly.",
                "options": {"max_tokens": 32768},
            },
            "compaction": {"model": "llama.cpp/compact"},
        },
        "permission": {"*": "deny", "read": "allow"},
        "custom": {"nested": [1, {"keep": True}]},
    }
    before = copy.deepcopy(original)

    updated = append_autonomous_artifact_contract(original)

    assert original == before
    assert updated["agent"]["build"]["prompt"] == (
        "Existing build instructions.\nKeep this line exactly.\n\n" + AUTONOMOUS_ARTIFACT_CONTRACT
    )
    changed = copy.deepcopy(updated)
    changed["agent"]["build"].pop("prompt")
    expected = copy.deepcopy(original)
    expected["agent"]["build"].pop("prompt")
    assert changed == expected


def test_missing_prompt_fails_closed_and_instruction_route_is_additive() -> None:
    base = {"model": "synthetic", "permission": {"*": "allow"}}
    with pytest.raises(AutonomousContractError, match="provider prompt"):
        append_autonomous_artifact_contract(base)

    first = add_autonomous_instruction_reference(base, "./autonomous-contract.md")
    second = add_autonomous_instruction_reference(first, "./autonomous-contract.md")
    assert first["instructions"] == ["./autonomous-contract.md"]
    assert second == first
    assert base == {"model": "synthetic", "permission": {"*": "allow"}}
    assert apply_autonomous_artifact_contract(
        base, instruction_path="./autonomous-contract.md"
    ) == first


@pytest.mark.parametrize(
    "config",
    [
        {"agent": []},
        {"agent": {"build": []}},
        {"agent": {"build": {"prompt": 7}}},
        {"agent": {"build": {"prompt": None}}},
    ],
)
def test_rejects_malformed_prompt_path(config: dict[str, object]) -> None:
    with pytest.raises(AutonomousContractError):
        append_autonomous_artifact_contract(config)


def test_instruction_route_rejects_malformed_existing_list() -> None:
    with pytest.raises(AutonomousContractError):
        add_autonomous_instruction_reference({"instructions": "bad"}, "contract.md")
    with pytest.raises(AutonomousContractError):
        add_autonomous_instruction_reference({"instructions": [1]}, "contract.md")


def test_early_runnable_addendum_is_exact_and_opt_in_only() -> None:
    assert EARLY_RUNNABLE_HYPOTHESIS_SCHEMA == "opencode-early-runnable-hypothesis-v1"
    assert EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM == (
        "As soon as you have a concrete transformation hypothesis, implement it in "
        "solver.py and check it with python3 tests.py. Use the training-pair feedback "
        "to refine the hypothesis and keep solver.py updated as you work."
    )
    assert effective_autonomous_artifact_contract() == AUTONOMOUS_ARTIFACT_CONTRACT
    effective = effective_autonomous_artifact_contract(early_runnable_hypothesis=True)
    assert effective == AUTONOMOUS_ARTIFACT_CONTRACT + "\n\n" + EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM
    import hashlib

    assert EARLY_RUNNABLE_HYPOTHESIS_SHA256 == hashlib.sha256(
        EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM.encode("utf-8")
    ).hexdigest()


def test_atomic_file_write_binds_source_and_destination_hashes(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    destination = tmp_path / "private" / "opencode.json"
    original = {"agent": {"build": {"prompt": "existing"}}, "other": {"v": 3}}
    source.write_text(json.dumps(original) + "\n", encoding="utf-8")

    receipt = write_autonomous_artifact_config(source, destination)

    loaded = json.loads(destination.read_text(encoding="utf-8"))
    assert loaded["agent"]["build"]["prompt"].endswith(AUTONOMOUS_ARTIFACT_CONTRACT)
    assert loaded["other"] == original["other"]
    assert receipt["source_sha256"]
    assert receipt["destination_sha256"]
    assert receipt["source"] == str(source)
    assert receipt["destination"] == str(destination)
    assert not list(destination.parent.glob("*.tmp"))


def test_atomic_file_write_can_use_additive_instruction_route(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    destination = tmp_path / "private" / "opencode.json"
    source.write_text(json.dumps({"model": "synthetic"}) + "\n", encoding="utf-8")

    receipt = write_autonomous_artifact_config(
        source,
        destination,
        instruction_path="./autonomous-contract.md",
    )

    loaded = json.loads(destination.read_text(encoding="utf-8"))
    assert loaded["instructions"] == ["./autonomous-contract.md"]
    assert "agent" not in loaded
    assert receipt["prompt_appended"] is False
    assert receipt["instruction_path"] == "./autonomous-contract.md"
