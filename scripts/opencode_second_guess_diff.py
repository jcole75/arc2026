#!/usr/bin/env python3
"""Strict, label-blind support for a compact second-best solver.py diff."""
from __future__ import annotations

from dataclasses import dataclass
import ast
import hashlib
import re


NO_ALTERNATIVE = "NO_ALTERNATIVE"
SECOND_GUESS_DIFF_PROMPT = """\
Your current solver.py passes every training example. Give one materially different,
plausible second-best general transformation. Return only a minimal unified diff for
solver.py, with no explanation and no tool calls. Keep the patch under {max_chars}
characters. If you do not have a defensible alternative, return exactly NO_ALTERNATIVE.
The host will apply the patch to a separate copy, require it to pass every training pair,
and use its test outputs only as attempt 2; the passing primary remains unchanged.
"""


class DiffRejected(ValueError):
    """The response is not one strict, applicable solver.py unified diff."""


@dataclass(frozen=True)
class AppliedAlternative:
    source: str
    primary_sha256: str
    alternative_sha256: str
    response_characters: int
    hunks: int


def prompt(max_chars: int = 6000) -> str:
    if max_chars < 256:
        raise ValueError("max_chars is too small")
    return SECOND_GUESS_DIFF_PROMPT.format(max_chars=max_chars).strip()


def _parse_range(value: str) -> tuple[int, int]:
    start_text, comma, count_text = value.partition(",")
    start = int(start_text)
    count = int(count_text) if comma else 1
    if start < 0 or count < 0:
        raise DiffRejected("negative hunk range")
    return start, count


def apply_solver_diff(primary_source: str, response: str, *, max_chars: int = 6000) -> AppliedAlternative | None:
    """Apply one exact unified diff whose only target is solver.py."""
    # The response grammar is deliberately literal and frozen.  In
    # particular, do not recover a patch from prose or a Markdown fence after
    # seeing which candidates appear useful.
    text = response.strip()
    if text == NO_ALTERNATIVE:
        return None
    if not text or len(text) > max_chars:
        raise DiffRejected("empty or oversized response")
    lines = text.splitlines(keepends=True)
    if len(lines) < 3 or not lines[0].startswith("--- ") or not lines[1].startswith("+++ "):
        raise DiffRejected("missing unified diff headers")
    old_name = lines[0][4:].strip().split("\t", 1)[0]
    new_name = lines[1][4:].strip().split("\t", 1)[0]
    allowed_old = {"solver.py", "a/solver.py"}
    allowed_new = {"solver.py", "b/solver.py"}
    if old_name not in allowed_old or new_name not in allowed_new:
        raise DiffRejected("patch target must be solver.py")
    if any(line.startswith(("--- ", "+++ ")) for line in lines[2:]):
        raise DiffRejected("multiple-file patch")

    original = primary_source.splitlines(keepends=True)
    output: list[str] = []
    source_cursor = 0
    index = 2
    hunks = 0
    hunk_pattern = re.compile(r"^@@ -(\d+(?:,\d+)?) \+(\d+(?:,\d+)?) @@(?:.*)\n?$")
    while index < len(lines):
        header = hunk_pattern.match(lines[index])
        if not header:
            raise DiffRejected("content outside a hunk")
        old_start, old_count = _parse_range(header.group(1))
        new_start, new_count = _parse_range(header.group(2))
        old_index = max(0, old_start - 1)
        if old_index < source_cursor or old_index > len(original):
            raise DiffRejected("overlapping or out-of-range hunk")
        output.extend(original[source_cursor:old_index])
        source_cursor = old_index
        index += 1
        consumed = produced = 0
        while index < len(lines) and not lines[index].startswith("@@ "):
            line = lines[index]
            if line.startswith("\\ No newline at end of file"):
                index += 1
                continue
            if not line or line[0] not in " +-":
                raise DiffRejected("invalid hunk line")
            payload = line[1:]
            if line[0] == " ":
                if source_cursor >= len(original) or original[source_cursor] != payload:
                    raise DiffRejected("context mismatch")
                output.append(payload)
                source_cursor += 1
                consumed += 1
                produced += 1
            elif line[0] == "-":
                if source_cursor >= len(original) or original[source_cursor] != payload:
                    raise DiffRejected("deletion mismatch")
                source_cursor += 1
                consumed += 1
            else:
                output.append(payload)
                produced += 1
            index += 1
        if consumed != old_count or produced != new_count:
            raise DiffRejected("hunk range count mismatch")
        hunks += 1
    if not hunks:
        raise DiffRejected("patch has no hunks")
    output.extend(original[source_cursor:])
    alternative = "".join(output)
    try:
        primary_tree = ast.parse(primary_source, filename="solver.py")
        tree = ast.parse(alternative, filename="solver.py")
    except SyntaxError as exc:
        raise DiffRejected(f"alternative is not valid Python: {exc.msg}") from exc
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "transform"
               for node in ast.walk(tree)):
        raise DiffRejected("alternative does not define transform")
    primary_sha = hashlib.sha256(primary_source.encode()).hexdigest()
    alternative_sha = hashlib.sha256(alternative.encode()).hexdigest()
    if primary_sha == alternative_sha:
        raise DiffRejected("alternative is identical to primary")
    if ast.dump(primary_tree, include_attributes=False) == ast.dump(tree, include_attributes=False):
        raise DiffRejected("alternative is only a formatting change")
    return AppliedAlternative(
        source=alternative,
        primary_sha256=primary_sha,
        alternative_sha256=alternative_sha,
        response_characters=len(text),
        hunks=hunks,
    )
