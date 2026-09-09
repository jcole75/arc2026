#!/usr/bin/env python3
"""Apply an opt-in autonomous-artifact prompt to an OpenCode config.

The helper is deliberately a config-only transformation.  It appends a small
``agent.build.prompt`` suffix while leaving the model, provider, permissions,
compaction settings, and every other config value untouched.  Evaluation
launchers can opt in by applying this function to their private workspace
config; this module does not alter any shared evaluator or fallback path.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


CONTRACT_SCHEMA = "opencode-autonomous-artifact-contract-v1"
AUTONOMOUS_ARTIFACT_CONTRACT = (
    "You are executing an autonomous ARC job. There is no interactive user. "
    "Implement a general transform in solver.py, test it on training examples only, "
    "resolve ambiguity by choosing the best supported hypothesis rather than asking "
    "the user, and save the artifact."
)
CONTRACT_SEPARATOR = "\n\n"

# This is a separate, opt-in treatment layered on the existing autonomous
# contract.  Keep the text stable: its digest is part of task/resume
# provenance and the preparation script uses it to distinguish the paired
# arms.
EARLY_RUNNABLE_HYPOTHESIS_SCHEMA = "opencode-early-runnable-hypothesis-v1"
EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM = (
    "As soon as you have a concrete transformation hypothesis, implement it in "
    "solver.py and check it with python3 tests.py. Use the training-pair feedback "
    "to refine the hypothesis and keep solver.py updated as you work."
)
EARLY_RUNNABLE_HYPOTHESIS_SHA256 = hashlib.sha256(
    EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM.encode("utf-8")
).hexdigest()


class AutonomousContractError(ValueError):
    """Raised when an OpenCode config cannot be safely augmented."""


def effective_autonomous_artifact_contract(
    *, early_runnable_hypothesis: bool = False,
) -> str:
    """Return the exact instruction text used by an autonomous task.

    The legacy contract is returned byte-for-byte when the treatment is off.
    The addendum is deliberately composed here rather than in a launcher so
    config staging, prompt provenance, and resume identity all hash the same
    effective text.
    """
    if type(early_runnable_hypothesis) is not bool:
        raise AutonomousContractError("early_runnable_hypothesis must be a boolean")
    if not early_runnable_hypothesis:
        return AUTONOMOUS_ARTIFACT_CONTRACT
    return AUTONOMOUS_ARTIFACT_CONTRACT + CONTRACT_SEPARATOR + EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM


def _mapping_copy(value: Mapping[str, Any], path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise AutonomousContractError(f"{path} must be an object")
    return copy.deepcopy(dict(value))


def append_autonomous_artifact_contract(
    config: Mapping[str, Any],
    *,
    contract: str = AUTONOMOUS_ARTIFACT_CONTRACT,
) -> dict[str, Any]:
    """Return ``config`` with an idempotent autonomous build prompt suffix.

    The input is never mutated.  The only semantic change is
    ``agent.build.prompt``.  Existing prompt text is retained byte-for-byte as
    the prefix.  This function intentionally requires an explicit prompt key:
    in OpenCode, adding ``agent.build.prompt`` when it was absent replaces the
    provider's built-in system prompt.  Use
    :func:`add_autonomous_instruction_reference` for that safe case.
    """

    if not isinstance(config, Mapping):
        raise AutonomousContractError("config must be an object")
    if not isinstance(contract, str) or not contract.strip():
        raise AutonomousContractError("contract must be a non-empty string")

    updated = _mapping_copy(config, "config")
    agent_value = updated.get("agent", {})
    if agent_value is None:
        raise AutonomousContractError("agent must be an object when present")
    agent = _mapping_copy(agent_value, "agent")
    build_value = agent.get("build", {})
    if build_value is None:
        raise AutonomousContractError("agent.build must be an object when present")
    build = _mapping_copy(build_value, "agent.build")
    if "prompt" not in build:
        raise AutonomousContractError(
            "agent.build.prompt is absent; adding it would replace OpenCode's "
            "provider prompt, so use an instructions file reference"
        )
    prompt_value = build["prompt"]
    if prompt_value is None:
        raise AutonomousContractError("agent.build.prompt must be a string when present")
    if not isinstance(prompt_value, str):
        raise AutonomousContractError("agent.build.prompt must be a string when present")

    if contract in prompt_value:
        prompt = prompt_value
    elif prompt_value.strip():
        prompt = prompt_value + CONTRACT_SEPARATOR + contract
    else:
        prompt = contract

    build["prompt"] = prompt
    agent["build"] = build
    updated["agent"] = agent
    return updated


def add_autonomous_instruction_reference(
    config: Mapping[str, Any],
    instruction_path: str,
) -> dict[str, Any]:
    """Append an instruction-file path without overriding OpenCode's base prompt.

    OpenCode combines ``instructions`` with its provider-specific system
    prompt.  The caller owns the referenced file and must write
    :data:`AUTONOMOUS_ARTIFACT_CONTRACT` to it.  This function only changes the
    path list and is idempotent.
    """

    if not isinstance(instruction_path, str) or not instruction_path.strip():
        raise AutonomousContractError("instruction_path must be a non-empty string")
    if "\x00" in instruction_path:
        raise AutonomousContractError("instruction_path must not contain NUL")
    if not isinstance(config, Mapping):
        raise AutonomousContractError("config must be an object")
    updated = _mapping_copy(config, "config")
    instructions_value = updated.get("instructions", [])
    if instructions_value is None:
        raise AutonomousContractError("instructions must be an array when present")
    if not isinstance(instructions_value, list) or not all(isinstance(item, str) for item in instructions_value):
        raise AutonomousContractError("instructions must be an array of strings")
    instructions = list(instructions_value)
    if instruction_path not in instructions:
        instructions.append(instruction_path)
    updated["instructions"] = instructions
    return updated


def apply_autonomous_artifact_contract(
    config: Mapping[str, Any],
    *,
    contract: str = AUTONOMOUS_ARTIFACT_CONTRACT,
    instruction_path: str | None = None,
) -> dict[str, Any]:
    """Apply the contract through the safe config route for this OpenCode version.

    Configs with an explicit ``agent.build.prompt`` receive an appended prompt.
    Configs using the built-in agent prompt must pass ``instruction_path``;
    the returned config then uses OpenCode's additive ``instructions`` feature.
    """

    agent = config.get("agent") if isinstance(config, Mapping) else None
    build = agent.get("build") if isinstance(agent, Mapping) else None
    if isinstance(build, Mapping) and "prompt" in build:
        return append_autonomous_artifact_contract(config, contract=contract)
    if instruction_path is None:
        return append_autonomous_artifact_contract(config, contract=contract)
    return add_autonomous_instruction_reference(config, instruction_path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_autonomous_artifact_config(
    source: Path,
    destination: Path | None = None,
    *,
    contract: str = AUTONOMOUS_ARTIFACT_CONTRACT,
    instruction_path: str | None = None,
) -> dict[str, Any]:
    """Atomically write an augmented private config and return provenance.

    ``destination`` defaults to ``source``.  The function uses a same-directory
    temporary file and ``os.replace`` so an interrupted write cannot publish a
    partial JSON config.  The returned hashes cover serialized bytes, not an
    inferred model request.
    """

    source = Path(source)
    destination = source if destination is None else Path(destination)
    raw = source.read_bytes()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AutonomousContractError(f"invalid JSON in {source}: {exc}") from exc
    updated = apply_autonomous_artifact_contract(
        parsed,
        contract=contract,
        instruction_path=instruction_path,
    )
    encoded = (json.dumps(updated, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "schema": CONTRACT_SCHEMA,
        "source": str(source),
        "destination": str(destination),
        "source_sha256": _sha256_bytes(raw),
        "destination_sha256": _sha256_bytes(encoded),
        "contract_sha256": _sha256_bytes(contract.encode("utf-8")),
        "prompt_appended": bool(
            isinstance(updated.get("agent"), Mapping)
            and isinstance(updated["agent"].get("build"), Mapping)
            and "prompt" in updated["agent"]["build"]
        ),
        "instruction_path": instruction_path,
    }


__all__ = [
    "AUTONOMOUS_ARTIFACT_CONTRACT",
    "CONTRACT_SCHEMA",
    "EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM",
    "EARLY_RUNNABLE_HYPOTHESIS_SCHEMA",
    "EARLY_RUNNABLE_HYPOTHESIS_SHA256",
    "AutonomousContractError",
    "add_autonomous_instruction_reference",
    "append_autonomous_artifact_contract",
    "apply_autonomous_artifact_contract",
    "effective_autonomous_artifact_contract",
    "write_autonomous_artifact_config",
]
