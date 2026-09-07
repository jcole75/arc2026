"""Label-safe counterexample-guided reveal primitives for ARC-AGI-2.

The complete task and verifier outcomes remain controller-side.  A model sees
only the training pairs listed in ``revealed_indices`` and test inputs without
outputs.  This module deliberately does not execute candidate programs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from typing import Any


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def stable_pair_order(task: dict[str, Any]) -> tuple[int, ...]:
    """Order training pairs by visible serialized size, then original index."""
    train = task.get("train")
    if not isinstance(train, list) or not train:
        raise ValueError("task must contain at least one training pair")
    for index, pair in enumerate(train):
        if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
            raise ValueError(f"training pair {index} must contain only input/output")
    return tuple(sorted(range(len(train)), key=lambda i: (len(_canonical_bytes(train[i])), i)))


def model_visible_task(task: dict[str, Any], revealed_indices: Sequence[int]) -> dict[str, Any]:
    """Return the only task projection allowed in the model-visible workspace."""
    train = task.get("train")
    test = task.get("test")
    if not isinstance(train, list) or not isinstance(test, list) or not test:
        raise ValueError("task must contain training pairs and test inputs")
    normalized_indices = tuple(int(index) for index in revealed_indices)
    if len(set(normalized_indices)) != len(normalized_indices):
        raise ValueError("revealed training indices must be unique")
    if any(index < 0 or index >= len(train) for index in normalized_indices):
        raise ValueError("revealed training index out of range")
    visible_test: list[dict[str, Any]] = []
    for index, row in enumerate(test):
        if not isinstance(row, dict) or set(row) != {"input"}:
            raise ValueError(f"test row {index} contains a label or is malformed")
        visible_test.append({"input": row["input"]})
    return {
        "train": [train[index] for index in normalized_indices],
        "test": visible_test,
    }


def next_probe_index(
    task: dict[str, Any], revealed_indices: Sequence[int]
) -> int | None:
    """Return the next unrevealed pair in the frozen order, if one exists."""
    order = stable_pair_order(task)
    revealed = tuple(int(index) for index in revealed_indices)
    if len(set(revealed)) != len(revealed) or any(index not in order for index in revealed):
        raise ValueError("invalid revealed training indices")
    return next((index for index in order if index not in revealed), None)


def model_visible_probe(
    task: dict[str, Any], revealed_indices: Sequence[int]
) -> dict[str, Any]:
    """Project revealed examples plus the next training input without its label.

    This supports successive prediction: the model predicts the probe output and
    emits a candidate program, then the controller either accepts the program
    after a private all-training verification or reveals the probe's true
    training output.  No test output is ever included.
    """
    visible = model_visible_task(task, revealed_indices)
    probe_index = next_probe_index(task, revealed_indices)
    train = task["train"]
    return {
        **visible,
        "probe": (
            None
            if probe_index is None
            else {"training_index": probe_index, "input": train[probe_index]["input"]}
        ),
    }


@dataclass(frozen=True)
class RevealDecision:
    status: str
    revealed_indices: tuple[int, ...]
    newly_revealed_index: int | None
    failing_indices: tuple[int, ...]


def next_reveal(
    task: dict[str, Any],
    revealed_indices: Sequence[int],
    training_pair_passes: Sequence[bool],
    *,
    reveal_cap: int | None = None,
) -> RevealDecision:
    """Choose one deterministic host-side counterexample or accept/escalate.

    ``training_pair_passes`` is produced by the host-only verifier over every
    training pair.  It must never be written into the model-visible workspace.
    """
    order = stable_pair_order(task)
    revealed = tuple(int(index) for index in revealed_indices)
    if not revealed:
        raise ValueError("at least one training pair must already be revealed")
    if len(set(revealed)) != len(revealed) or any(index not in order for index in revealed):
        raise ValueError("invalid revealed training indices")
    if len(training_pair_passes) != len(order) or any(
        not isinstance(value, bool) for value in training_pair_passes
    ):
        raise ValueError("verifier result must contain one boolean per training pair")
    if reveal_cap is not None and reveal_cap < 1:
        raise ValueError("reveal_cap must be positive")

    failing = tuple(index for index in order if not training_pair_passes[index])
    if not failing:
        return RevealDecision("accept", revealed, None, failing)

    hidden_failing = tuple(index for index in failing if index not in revealed)
    if not hidden_failing:
        return RevealDecision("repair_revealed", revealed, None, failing)
    if reveal_cap is not None and len(revealed) >= reveal_cap:
        return RevealDecision("escalate", revealed, None, failing)

    newly_revealed = hidden_failing[0]
    return RevealDecision(
        "reveal_counterexample",
        (*revealed, newly_revealed),
        newly_revealed,
        failing,
    )


def initial_reveal(task: dict[str, Any], count: int = 1) -> tuple[int, ...]:
    """Return ``count`` smallest deterministic training pairs.

    The one-pair default preserves the original protocol.  A two-pair start is
    useful for testing whether a minimally informative initial hypothesis can
    avoid the long corrective conversations observed in the one-pair arm.
    """
    order = stable_pair_order(task)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("initial reveal count must be a positive integer")
    if count > len(order):
        raise ValueError("initial reveal count exceeds training-pair count")
    return order[:count]
