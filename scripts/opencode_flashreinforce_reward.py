#!/usr/bin/env python3
"""Label-safe leave-one-training-pair-out reward for agentic ARC RL.

This module is a CPU contract gate for a future FlashREINFORCE adapter.  It
does not launch a model or optimizer.  The model-facing episode contains the
visible training pairs and only the withheld training input.  The withheld
output stays in a host-only payload and is used after the agent turn ends.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

try:
    from . import eval_opencode_precommit_reconcile_arc2 as protocol
except ImportError:
    import eval_opencode_precommit_reconcile_arc2 as protocol


SCHEMA = "opencode-flashreinforce-training-episode-v1"
REWARD_SCHEMA = "opencode-flashreinforce-training-reward-v1"

# Held-out generalization contributes 0.75 of the total score.  Compilation
# and visible-pair fit provide a small gradient when exact successes are still
# sparse, but cannot produce the maximum reward without held-out exactness.
REWARD_WEIGHTS = {
    "compile_ok": 0.02,
    "visible_shape_fraction": 0.03,
    "visible_mean_cell_accuracy": 0.10,
    "visible_exact_fraction": 0.10,
    "heldout_shape": 0.10,
    "heldout_cell_accuracy": 0.20,
    "heldout_exact": 0.45,
}


class RewardContractError(ValueError):
    """The episode or source violates the label-safe reward contract."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise RewardContractError("episode is not finite JSON") from exc


def _grid(value: Any, label: str) -> list[list[int]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise RewardContractError(f"{label} must be a non-empty row sequence")
    rows: list[list[int]] = []
    width: int | None = None
    for row_index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or not row:
            raise RewardContractError(f"{label}[{row_index}] must be a non-empty row")
        converted: list[int] = []
        for column_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise RewardContractError(
                    f"{label}[{row_index}][{column_index}] must be an integer color 0-9"
                )
            converted.append(cell)
        width = len(converted) if width is None else width
        if len(converted) != width:
            raise RewardContractError(f"{label} must be rectangular")
        rows.append(converted)
    if len(rows) > 30 or (width or 0) > 30:
        raise RewardContractError(f"{label} exceeds ARC's 30x30 limit")
    return rows


def _pair(value: Any, label: str) -> dict[str, list[list[int]]]:
    if not isinstance(value, Mapping) or set(value) != {"input", "output"}:
        raise RewardContractError(f"{label} must contain exactly input and output")
    return {
        "input": _grid(value["input"], f"{label}.input"),
        "output": _grid(value["output"], f"{label}.output"),
    }


@dataclass(frozen=True)
class TrainingEpisode:
    task_id: str
    holdout_index: int
    model_task: dict[str, list[dict[str, list[list[int]]]]]
    _host_reward_payload: dict[str, Any]
    episode_sha256: str

    def host_reward_payload(self) -> dict[str, Any]:
        """Return a defensive copy for the host-only post-turn grader."""
        return json.loads(_canonical(self._host_reward_payload))

    def label_json(self) -> str:
        """Serialize the host-only payload for Molt's separate label column."""
        return _canonical(self._host_reward_payload).decode("utf-8")


def make_leave_one_out_episode(
    *, task_id: str, training_task: Mapping[str, Any], holdout_index: int
) -> TrainingEpisode:
    """Create an episode from a training-only task, rejecting evaluation data.

    ``training_task`` deliberately accepts exactly one ``train`` key.  A caller
    cannot accidentally pass public-evaluation test inputs or labels through
    this API and then misdescribe them as training data.
    """
    if not isinstance(task_id, str) or not task_id:
        raise RewardContractError("task_id must be a non-empty string")
    if not isinstance(training_task, Mapping) or set(training_task) != {"train"}:
        raise RewardContractError("training_task must contain exactly the train key")
    raw_pairs = training_task["train"]
    if not isinstance(raw_pairs, list) or len(raw_pairs) < 2:
        raise RewardContractError("at least two training pairs are required")
    if isinstance(holdout_index, bool) or not isinstance(holdout_index, int):
        raise RewardContractError("holdout_index must be an integer")
    if not 0 <= holdout_index < len(raw_pairs):
        raise RewardContractError("holdout_index is outside the training pairs")
    pairs = [_pair(pair, f"train[{index}]") for index, pair in enumerate(raw_pairs)]
    heldout = pairs[holdout_index]
    visible = [pair for index, pair in enumerate(pairs) if index != holdout_index]
    model_task = {
        "train": visible,
        "test": [{"input": heldout["input"]}],
    }
    host_payload = {
        "schema": SCHEMA,
        "task_id": task_id,
        "holdout_index": holdout_index,
        "visible": visible,
        "heldout": heldout,
        "source_dataset_scope": "training_pairs_only",
        "evaluation_query_labels_used": False,
    }
    return TrainingEpisode(
        task_id=task_id,
        holdout_index=holdout_index,
        model_task=json.loads(_canonical(model_task)),
        _host_reward_payload=host_payload,
        episode_sha256=hashlib.sha256(_canonical(host_payload)).hexdigest(),
    )


def episode_from_label(value: str | Mapping[str, Any]) -> TrainingEpisode:
    """Reconstruct and authenticate an episode from Molt's host-side label."""
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise RewardContractError("episode label is not valid JSON") from exc
    elif isinstance(value, Mapping):
        payload = json.loads(_canonical(value))
    else:
        raise RewardContractError("episode label must be JSON text or an object")
    if not isinstance(payload, Mapping) or payload.get("schema") != SCHEMA:
        raise RewardContractError("episode label has the wrong schema")
    required = {
        "schema", "task_id", "holdout_index", "visible", "heldout",
        "source_dataset_scope", "evaluation_query_labels_used",
    }
    if set(payload) != required:
        raise RewardContractError("episode label has missing or unknown fields")
    if payload.get("source_dataset_scope") != "training_pairs_only":
        raise RewardContractError("episode label is not training-only")
    if payload.get("evaluation_query_labels_used") is not False:
        raise RewardContractError("episode label claims evaluation query labels")
    visible = payload.get("visible")
    if not isinstance(visible, list):
        raise RewardContractError("episode label visible pairs must be a list")
    holdout_index = payload.get("holdout_index")
    if isinstance(holdout_index, bool) or not isinstance(holdout_index, int):
        raise RewardContractError("episode label holdout_index must be an integer")
    if not 0 <= holdout_index <= len(visible):
        raise RewardContractError("episode label holdout_index is outside the reconstructed task")
    pairs = list(visible)
    pairs.insert(holdout_index, payload.get("heldout"))
    episode = make_leave_one_out_episode(
        task_id=payload.get("task_id"),
        training_task={"train": pairs},
        holdout_index=holdout_index,
    )
    if _canonical(episode.host_reward_payload()) != _canonical(payload):
        raise RewardContractError("episode label does not round-trip canonically")
    return episode


_SCORER = r'''import json
from pathlib import Path


def grid(value):
    if not isinstance(value, (list, tuple)) or not value:
        raise TypeError("grid is empty or not a sequence")
    rows = [list(row) for row in value]
    if any(not row for row in rows) or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("grid is empty or nonrectangular")
    if len(rows) > 30 or len(rows[0]) > 30:
        raise ValueError("grid exceeds 30x30")
    for row in rows:
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ValueError("grid contains a non-integer ARC color")
    return rows


def metric(transform, pair):
    original = grid(pair["input"])
    supplied = [row[:] for row in original]
    expected = grid(pair["output"])
    try:
        actual = grid(transform(supplied))
    except BaseException as exc:
        return {"executed": False, "shape": False, "cell_accuracy": 0.0,
                "exact": False, "error": f"{type(exc).__name__}:{exc}"[:300]}
    mutated = supplied != original
    same_shape = len(actual) == len(expected) and len(actual[0]) == len(expected[0])
    if same_shape:
        total = sum(len(row) for row in expected)
        matches = sum(
            actual[r][c] == expected[r][c]
            for r, row in enumerate(expected) for c in range(len(row))
        )
        accuracy = matches / max(1, total)
    else:
        accuracy = 0.0
    exact = bool(not mutated and actual == expected)
    return {"executed": True, "shape": same_shape, "cell_accuracy": accuracy,
            "exact": exact, "input_mutated": mutated}


payload = json.loads(Path("reward_data.json").read_text())
report = {"compile_ok": False, "visible": [], "heldout": None, "errors": []}
try:
    source = Path("solver.py").read_text()
    namespace = {"__name__": "flashreinforce_arc_candidate", "__file__": "/workspace/solver.py"}
    exec(compile(source, "/workspace/solver.py", "exec"), namespace)
    transform = namespace["transform"]
    if not callable(transform):
        raise TypeError("transform is not callable")
    report["compile_ok"] = True
except BaseException as exc:
    report["errors"].append(f"compile_or_import:{type(exc).__name__}:{exc}"[:500])
else:
    report["visible"] = [metric(transform, pair) for pair in payload["visible"]]
    report["heldout"] = metric(transform, payload["heldout"])
print("FLASHREINFORCE_ARC_REWARD=" + json.dumps(report, sort_keys=True, separators=(",", ":")))
'''


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _reward_from_report(report: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    visible = report.get("visible") if isinstance(report.get("visible"), list) else []
    heldout = report.get("heldout") if isinstance(report.get("heldout"), Mapping) else {}
    components = {
        "compile_ok": float(bool(report.get("compile_ok"))),
        "visible_shape_fraction": _mean([float(bool(row.get("shape"))) for row in visible]),
        "visible_mean_cell_accuracy": _mean([
            float(row.get("cell_accuracy") or 0.0) for row in visible
        ]),
        "visible_exact_fraction": _mean([float(bool(row.get("exact"))) for row in visible]),
        "heldout_shape": float(bool(heldout.get("shape"))),
        "heldout_cell_accuracy": float(heldout.get("cell_accuracy") or 0.0),
        "heldout_exact": float(bool(heldout.get("exact"))),
    }
    reward = sum(REWARD_WEIGHTS[name] * value for name, value in components.items())
    return round(max(0.0, min(1.0, reward)), 8), components


def grade_training_episode(
    source: bytes,
    *,
    source_sha256: str,
    episode: TrainingEpisode,
    scratch_parent: Path,
    timeout_seconds: float = 15.0,
    bwrap_bin: str = "/usr/bin/bwrap",
) -> dict[str, Any]:
    """Grade one completed source artifact outside the model environment."""
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != source_sha256:
        raise RewardContractError("immutable source hash mismatch")
    if not isinstance(episode, TrainingEpisode):
        raise RewardContractError("episode must be a TrainingEpisode")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise RewardContractError("timeout_seconds must be numeric")
    if not math.isfinite(float(timeout_seconds)) or not 0 < timeout_seconds <= 120:
        raise RewardContractError("timeout_seconds must be finite, positive, and at most 120")
    if not scratch_parent.is_dir():
        raise RewardContractError("scratch_parent must be an existing directory")

    started = time.monotonic()
    base = {
        "schema": REWARD_SCHEMA,
        "status": "unavailable",
        "reward": None,
        "task_id": episode.task_id,
        "holdout_index": episode.holdout_index,
        "episode_sha256": episode.episode_sha256,
        "source_sha256": source_sha256,
        "training_pairs_only": True,
        "evaluation_query_labels_used": False,
        "model_saw_heldout_output": False,
    }
    with tempfile.TemporaryDirectory(prefix="flashreinforce-reward-", dir=scratch_parent) as temporary:
        root = Path(temporary)
        (root / "solver.py").write_bytes(source)
        (root / "reward_data.json").write_bytes(_canonical(episode.host_reward_payload()))
        (root / "score_reward.py").write_text(_SCORER, encoding="utf-8")
        try:
            result = protocol._run_solver_command(
                root,
                ["/usr/bin/python3", "score_reward.py"],
                bwrap_bin=bwrap_bin,
                sandbox=True,
                sandbox_network_mode="isolated",
                timeout_s=float(timeout_seconds),
            )
        except subprocess.TimeoutExpired:
            return {**base, "status": "timeout", "seconds": time.monotonic() - started}
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return {
                **base,
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "seconds": time.monotonic() - started,
            }
        marker = "FLASHREINFORCE_ARC_REWARD="
        encoded = next(
            (line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)),
            None,
        )
        if result.returncode != 0 or encoded is None:
            return {
                **base,
                "error": (result.stdout + "\n" + result.stderr).strip()[-500:],
                "seconds": time.monotonic() - started,
            }
        try:
            report = json.loads(encoded)
        except json.JSONDecodeError as exc:
            return {
                **base,
                "error": f"invalid scorer JSON: {exc}"[:500],
                "seconds": time.monotonic() - started,
            }
    reward, components = _reward_from_report(report)
    heldout = report.get("heldout") if isinstance(report.get("heldout"), Mapping) else {}
    return {
        **base,
        "status": "scored",
        "reward": reward,
        "weights": REWARD_WEIGHTS,
        "components": components,
        "heldout_exact": bool(heldout.get("exact")),
        "visible_exact_fraction": components["visible_exact_fraction"],
        "compile_ok": bool(report.get("compile_ok")),
        "diagnostics": report,
        "seconds": time.monotonic() - started,
    }


def summarize_reward_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Publish the promotion statistics required before an optimizer canary."""
    scored = [row for row in records if row.get("status") == "scored"]
    heldout = [row for row in scored if row.get("heldout_exact") is True]
    rewards = [float(row["reward"]) for row in scored]
    return {
        "schema": "opencode-flashreinforce-reward-audit-v1",
        "records": len(records),
        "scored": len(scored),
        "unavailable_or_timeout": len(records) - len(scored),
        "heldout_exact": len(heldout),
        "heldout_exact_rate": len(heldout) / len(scored) if scored else None,
        "reward_min": min(rewards) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
        "reward_variance_present": len(set(rewards)) > 1,
        "initial_ten_percent_gate_passed": bool(scored and len(heldout) / len(scored) >= 0.10),
        "evaluation_query_labels_used": False,
    }
