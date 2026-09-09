#!/usr/bin/env python3
"""Build and validate a label-safe RLM pseudocode handoff.

The handoff is deliberately a small interchange object.  It binds a frozen ARC
panel to pseudocode produced by a teacher, but carries no executable source,
query outputs, or labels.  The schema and input/provenance hashes are the main
isolation boundary.  A few explicit marker checks catch accidental code or
answer serialization without pretending that free-text inspection can prove
the absence of hidden information.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.parse import urlsplit


SCHEMA = "opencode-rlm-pseudocode-handoff-v1"
CODER_BINDING_SCHEMA = "opencode-rlm-pseudocode-coder-input-v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "version",
        "panel_sha256",
        "task_digest",
        "coverage",
        "teacher",
        "query_inputs_visible_to_teacher",
        "handoff_contains_query_inputs",
        "query_labels_deployed",
        "query_outputs_available",
        "entries",
    }
)
_TEACHER_KEYS = frozenset(
    {
        "model_family",
        "model_id",
        "endpoint",
        "seed",
        "prompt_sha256",
        "rlm_config_sha256",
        "helper_journal_sha256",
        "teacher_records_sha256",
    }
)
_ENTRY_KEYS = frozenset({"task_id", "pseudocode", "pseudocode_sha256"})

# These are deliberately explicit serialization markers.  Do not expand this
# into a language or keyword blacklist: a teacher may use ordinary pseudocode
# words such as "if", "for", "output", or "Python-like" in an explanation.
_EXPLICIT_CONTAMINATION = (
    re.compile(r"(?im)^\s*(?:def|class)\s+[A-Za-z_]"),
    re.compile(r"(?im)\bsolver\.py\b"),
    re.compile(r"(?im)\b(?:final\s+answers?|test_outputs?|query_outputs?|submission\.json)\b"),
    re.compile(r"(?im)^\s*(?:official[_ ]score|query[_ ]score|accuracy)\s*[:=]"),
)
_FENCE_RE = re.compile(r"(?ms)```(?P<language>[^\n`]*)\n?(?P<body>.*?)```")
_PYTHON_LANGUAGES = frozenset({"python", "python3", "py"})


class HandoffError(ValueError):
    """Raised when a handoff is not safe to exchange between coder arms."""


def canonical_json(value: Any) -> bytes:
    """Return stable JSON bytes for content digests."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hash(value: str, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise HandoffError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _read_bytes(value: bytes | str | Path) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (str, Path)):
        return Path(value).read_bytes()
    raise TypeError(f"expected bytes or path, got {type(value).__name__}")


def _checked_panel(panel: Any) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Copy a panel while rejecting test labels and unexpected fields."""

    if not isinstance(panel, dict) or not panel:
        raise HandoffError("panel must be a nonempty task mapping")
    checked: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for task_id, task in panel.items():
        if not isinstance(task_id, str) or not task_id:
            raise HandoffError("panel task IDs must be nonempty strings")
        if not isinstance(task, dict) or set(task) != {"train", "test"}:
            raise HandoffError(f"task {task_id} has unexpected fields")
        train = task["train"]
        test = task["test"]
        if not isinstance(train, list) or not train or not isinstance(test, list):
            raise HandoffError(f"task {task_id} has invalid train/test lists")
        checked_train: list[dict[str, Any]] = []
        for pair_index, pair in enumerate(train):
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise HandoffError(f"task {task_id} training pair is not input/output")
            checked_train.append(
                {
                    "input": _checked_grid(pair["input"], f"{task_id}.train[{pair_index}].input"),
                    "output": _checked_grid(pair["output"], f"{task_id}.train[{pair_index}].output"),
                }
            )
        checked_test: list[dict[str, Any]] = []
        for query_index, query in enumerate(test):
            if not isinstance(query, dict) or set(query) != {"input"}:
                raise HandoffError(f"task {task_id} contains a query label/output")
            checked_test.append(
                {"input": _checked_grid(query["input"], f"{task_id}.test[{query_index}].input")}
            )
        checked[task_id] = {"train": checked_train, "test": checked_test}
    return {task_id: checked[task_id] for task_id in sorted(checked)}


def _checked_grid(value: Any, label: str) -> list[list[int]]:
    """Validate an ARC grid before it enters the handoff digest."""

    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        raise HandoffError(f"{label} must be a nonempty rectangular integer grid")
    width = len(value[0])
    if width == 0 or any(len(row) != width for row in value):
        raise HandoffError(f"{label} must be rectangular")
    checked: list[list[int]] = []
    for row_index, row in enumerate(value):
        checked_row: list[int] = []
        for column_index, color in enumerate(row):
            if isinstance(color, bool) or not isinstance(color, int) or not 0 <= color <= 9:
                raise HandoffError(f"{label}[{row_index}][{column_index}] must be an ARC color integer")
            checked_row.append(color)
        checked.append(checked_row)
    return checked


def task_digest(panel: Mapping[str, Any]) -> str:
    """Digest only the label-safe panel representation."""

    return sha256_bytes(canonical_json(_checked_panel(dict(panel))))


def validate_pseudocode_text(text: str) -> None:
    """Reject explicit serialized code/answer markers.

    This is a supplemental sanity check.  It is not treated as a proof that a
    free-text teacher response contains no hidden information; that guarantee
    comes from the teacher prompt, frozen provenance, exact schema, and keeping
    query labels out of the model process.
    """

    if not isinstance(text, str) or not text.strip():
        raise HandoffError("pseudocode must be nonempty text")
    if len(text) > 100_000:
        raise HandoffError("pseudocode exceeds the handoff size bound")
    if "\x00" in text or any(ord(char) < 9 and char not in "\n\r" for char in text):
        raise HandoffError("pseudocode contains a control character")
    for pattern in _EXPLICIT_CONTAMINATION:
        if pattern.search(text):
            raise HandoffError("pseudocode contains an executable/query-answer marker")
    for fence in _FENCE_RE.finditer(text):
        body = fence.group("body")
        language = fence.group("language").strip().split(None, 1)[0].lower() if fence.group("language").strip() else ""
        if re.search(r"(?im)^\s*def\s+transform\s*\(", body) or re.search(
            r"(?im)^\s*(?:transform|solve)\s*=", body
        ):
            raise HandoffError("pseudocode fence contains an executable transform marker")
        if language in _PYTHON_LANGUAGES:
            try:
                tree = ast.parse(body)
            except SyntaxError:
                continue
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                for node in ast.walk(tree)
            ):
                raise HandoffError("pseudocode fence contains executable Python")


def _validate_endpoint(endpoint: Any) -> None:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise HandoffError("teacher endpoint must be nonempty text")
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HandoffError("teacher endpoint must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise HandoffError("teacher endpoint may not contain credentials, query, or fragment")


def _validate_teacher(teacher: Any) -> None:
    if not isinstance(teacher, dict) or set(teacher) != _TEACHER_KEYS:
        raise HandoffError("teacher provenance fields differ from the frozen schema")
    for key in ("model_family", "model_id"):
        if not isinstance(teacher[key], str) or not teacher[key].strip():
            raise HandoffError(f"teacher {key} must be nonempty text")
    _validate_endpoint(teacher["endpoint"])
    if isinstance(teacher["seed"], bool) or not isinstance(teacher["seed"], int):
        raise HandoffError("teacher seed must be an integer")
    for key in ("prompt_sha256", "rlm_config_sha256", "teacher_records_sha256"):
        _hash(teacher[key], f"teacher.{key}")
    journals = teacher["helper_journal_sha256"]
    if not isinstance(journals, list):
        raise HandoffError("teacher.helper_journal_sha256 must be a list")
    for index, value in enumerate(journals):
        _hash(value, f"teacher.helper_journal_sha256[{index}]")


def validate_handoff_payload(payload: Any, panel_bytes: bytes | str | Path) -> dict[str, Any]:  # noqa: PLR0912
    """Validate a decoded handoff against the exact frozen panel bytes."""

    if not isinstance(payload, dict) or set(payload) != _TOP_LEVEL_KEYS:
        raise HandoffError("handoff fields differ from the frozen schema")
    if payload["schema"] != SCHEMA or payload["version"] != 1:
        raise HandoffError("handoff schema/version differs")
    raw_panel = _read_bytes(panel_bytes)
    panel = _checked_panel(json.loads(raw_panel))
    expected_panel_sha = sha256_bytes(raw_panel)
    if payload["panel_sha256"] != expected_panel_sha:
        raise HandoffError("panel SHA-256 differs from the handoff")
    _hash(payload["panel_sha256"], "panel_sha256")
    expected_digest = sha256_bytes(canonical_json(panel))
    if payload["task_digest"] != expected_digest:
        raise HandoffError("task digest differs from the handoff")
    _hash(payload["task_digest"], "task_digest")
    if payload["coverage"] != len(panel):
        raise HandoffError("handoff coverage differs from the panel")
    _validate_teacher(payload["teacher"])
    if not isinstance(payload["query_inputs_visible_to_teacher"], bool):
        raise HandoffError("query_inputs_visible_to_teacher must be boolean")
    if payload["handoff_contains_query_inputs"] is not False:
        raise HandoffError("handoff must not contain query inputs")
    if payload["query_labels_deployed"] is not False:
        raise HandoffError("query labels must be explicitly absent")
    if payload["query_outputs_available"] is not False:
        raise HandoffError("query outputs must be explicitly unavailable")

    entries = payload["entries"]
    if not isinstance(entries, list):
        raise HandoffError("handoff entries must be a list")
    if any(not isinstance(item, dict) for item in entries):
        raise HandoffError("handoff entry must be an object")
    if [item.get("task_id") for item in entries] != sorted(panel):
        raise HandoffError("handoff entries are missing, duplicated, or unordered")
    for item in entries:
        if not isinstance(item, dict) or set(item) != _ENTRY_KEYS:
            raise HandoffError("entry contains source, code, query, score, or unknown fields")
        task_id = item["task_id"]
        if task_id not in panel:
            raise HandoffError(f"entry task is not in the frozen panel: {task_id}")
        validate_pseudocode_text(item["pseudocode"])
        expected_pseudocode_sha = sha256_bytes(item["pseudocode"].encode("utf-8"))
        if item["pseudocode_sha256"] != expected_pseudocode_sha:
            raise HandoffError(f"pseudocode hash differs for {task_id}")
        _hash(item["pseudocode_sha256"], f"entries[{task_id}].pseudocode_sha256")
    return payload


def build_handoff(  # noqa: PLR0913
    panel_bytes: bytes | str | Path,
    pseudocode_by_task: Mapping[str, str],
    *,
    teacher_model_family: str,
    teacher_model_id: str,
    teacher_endpoint: str,
    seed: int,
    prompt_sha256: str,
    rlm_config_sha256: str,
    helper_journal_sha256: Sequence[str],
    teacher_records_sha256: str,
    query_inputs_visible_to_teacher: bool,
) -> dict[str, Any]:
    """Build a deterministic handoff from a label-safe panel and text entries."""

    raw_panel = _read_bytes(panel_bytes)
    panel = _checked_panel(json.loads(raw_panel))
    if set(pseudocode_by_task) != set(panel):
        raise HandoffError("pseudocode coverage differs from the fixed panel")
    entries = []
    for task_id in sorted(panel):
        pseudocode = pseudocode_by_task[task_id]
        validate_pseudocode_text(pseudocode)
        entries.append(
            {
                "task_id": task_id,
                "pseudocode": pseudocode,
                "pseudocode_sha256": sha256_bytes(pseudocode.encode("utf-8")),
            }
        )
    payload = {
        "schema": SCHEMA,
        "version": 1,
        "panel_sha256": sha256_bytes(raw_panel),
        "task_digest": sha256_bytes(canonical_json(panel)),
        "coverage": len(panel),
        "teacher": {
            "model_family": teacher_model_family,
            "model_id": teacher_model_id,
            "endpoint": teacher_endpoint,
            "seed": seed,
            "prompt_sha256": prompt_sha256,
            "rlm_config_sha256": rlm_config_sha256,
            "helper_journal_sha256": list(helper_journal_sha256),
            "teacher_records_sha256": teacher_records_sha256,
        },
        "query_inputs_visible_to_teacher": query_inputs_visible_to_teacher,
        "handoff_contains_query_inputs": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "entries": entries,
    }
    return validate_handoff_payload(payload, raw_panel)


def serialize_handoff(payload: Mapping[str, Any]) -> bytes:
    """Serialize deterministically; callers should validate before writing."""

    return (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _path_has_symlink_parent(path: Path) -> bool:
    current = path
    while current != current.parent:
        if current.exists() and current.is_symlink():
            return True
        current = current.parent
    return False


def _publish_immutable(path: Path, data: bytes) -> None:
    """Publish complete bytes with create-once and interruption-safe semantics."""

    if path.parent.is_symlink() or _path_has_symlink_parent(path.parent):
        raise HandoffError(f"handoff parent is a symlink: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise HandoffError(f"handoff path is a symlink: {path}")
    if path.exists():
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise HandoffError(f"cannot read existing handoff: {path}") from exc
        if existing != data:
            raise HandoffError(f"handoff collision: {path}")
        return

    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Hard-link publication is create-once: another complete handoff
            # cannot be replaced by a later process.
            os.link(temporary, path)
        except FileExistsError as exc:
            if path.is_symlink() or path.read_bytes() != data:
                raise HandoffError(f"handoff collision: {path}") from exc
        else:
            _fsync_directory(path.parent)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


def write_handoff(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Publish once and return the exact file SHA-256."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = serialize_handoff(payload)
    _publish_immutable(target, data)
    return sha256_bytes(data)


def load_handoff(path: str | Path, panel_bytes: bytes | str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    payload = json.loads(raw)
    return validate_handoff_payload(payload, panel_bytes)


def shared_coder_input_identity(
    handoff_bytes: bytes | str | Path, panel_bytes: bytes | str | Path
) -> dict[str, str]:
    """Return intended shared-input digests; this does not prove HTTP consumption."""

    raw_handoff = _read_bytes(handoff_bytes)
    payload = validate_handoff_payload(json.loads(raw_handoff), panel_bytes)
    return {
        "handoff_sha256": sha256_bytes(raw_handoff),
        "panel_sha256": payload["panel_sha256"],
        "task_digest": payload["task_digest"],
        "entries_sha256": sha256_bytes(canonical_json(payload["entries"])),
    }


def make_coder_binding(
    handoff_bytes: bytes | str | Path,
    panel_bytes: bytes | str | Path,
    *,
    coder_arm: str,
    coder_model_id: str,
) -> dict[str, Any]:
    """Describe intended coder inputs without copying labels or claiming routing proof."""

    if not isinstance(coder_arm, str) or not coder_arm.strip():
        raise HandoffError("coder arm must be nonempty text")
    if not isinstance(coder_model_id, str) or not coder_model_id.strip():
        raise HandoffError("coder model ID must be nonempty text")
    return {
        "schema": CODER_BINDING_SCHEMA,
        "coder_arm": coder_arm,
        "coder_model_id": coder_model_id,
        "shared_input": shared_coder_input_identity(handoff_bytes, panel_bytes),
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--panel", type=Path, required=True)
    build.add_argument("--pseudocode-json", type=Path, required=True, help="JSON object mapping task IDs to text")
    build.add_argument("--teacher-model-family", required=True)
    build.add_argument("--teacher-model-id", required=True)
    build.add_argument("--teacher-endpoint", required=True)
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--prompt-sha256", required=True)
    build.add_argument("--rlm-config-sha256", required=True)
    build.add_argument("--helper-journal-sha256", action="append", default=[])
    build.add_argument("--teacher-records-sha256", required=True)
    build.add_argument("--query-inputs-visible-to-teacher", action="store_true")
    build.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("validate")
    check.add_argument("--panel", type=Path, required=True)
    check.add_argument("--handoff", type=Path, required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "build":
        pseudocode = json.loads(args.pseudocode_json.read_text())
        if not isinstance(pseudocode, dict):
            raise HandoffError("--pseudocode-json must contain an object")
        payload = build_handoff(
            args.panel.read_bytes(),
            pseudocode,
            teacher_model_family=args.teacher_model_family,
            teacher_model_id=args.teacher_model_id,
            teacher_endpoint=args.teacher_endpoint,
            seed=args.seed,
            prompt_sha256=args.prompt_sha256,
            rlm_config_sha256=args.rlm_config_sha256,
            helper_journal_sha256=args.helper_journal_sha256,
            teacher_records_sha256=args.teacher_records_sha256,
            query_inputs_visible_to_teacher=args.query_inputs_visible_to_teacher,
        )
        digest = write_handoff(args.output, payload)
        print(json.dumps({"output": str(args.output), "handoff_sha256": digest, "coverage": payload["coverage"]}))
        return
    payload = load_handoff(args.handoff, args.panel.read_bytes())
    print(
        json.dumps(
            {
                "handoff": str(args.handoff),
                "handoff_sha256": sha256_bytes(args.handoff.read_bytes()),
                "panel_sha256": payload["panel_sha256"],
                "coverage": payload["coverage"],
                "status": "valid",
            }
        )
    )


if __name__ == "__main__":
    main()
