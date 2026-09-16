#!/usr/bin/env python3
"""Strict label-blind exact-replacement format for a compact second solver."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json


class ReplacementRejected(ValueError):
    pass


@dataclass(frozen=True)
class AppliedReplacement:
    source: str
    primary_sha256: str
    alternative_sha256: str
    response_characters: int


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "solver_exact_replacement",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["replace", "no_alternative"]},
                "old": {"type": "string"},
                "new": {"type": "string"},
            },
            "required": ["action", "old", "new"],
            "additionalProperties": False,
        },
    },
}


def prompt(max_chars: int = 6000) -> str:
    return (
        "The current solver.py passes every training example. Propose one materially different, "
        "plausible second-best general transformation as one exact contiguous replacement. "
        "For action=replace, old must be a verbatim substring of the supplied solver.py occurring "
        "exactly once, and new is its replacement. Keep old plus new under "
        f"{max_chars} characters. Use action=no_alternative with empty old and new if no defensible "
        "training-consistent alternative exists. The primary remains unchanged; the host will apply "
        "and training-verify this replacement in isolation."
    )


def apply_replacement(primary_source: str, response: str, *, max_chars: int = 6000) -> AppliedReplacement | None:
    if not response or len(response) > max_chars * 2:
        raise ReplacementRejected("empty or oversized response")
    try:
        value = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ReplacementRejected("response is not JSON") from exc
    if not isinstance(value, dict) or set(value) != {"action", "old", "new"}:
        raise ReplacementRejected("response keys differ from schema")
    action, old, new = value["action"], value["old"], value["new"]
    if not isinstance(old, str) or not isinstance(new, str):
        raise ReplacementRejected("old and new must be strings")
    if action == "no_alternative":
        if old or new:
            raise ReplacementRejected("no_alternative must use empty old and new")
        return None
    if action != "replace":
        raise ReplacementRejected("unknown action")
    if not old or len(old) + len(new) > max_chars:
        raise ReplacementRejected("empty or oversized replacement")
    if primary_source.count(old) != 1:
        raise ReplacementRejected("old substring must occur exactly once")
    alternative = primary_source.replace(old, new, 1)
    try:
        primary_tree = ast.parse(primary_source, filename="solver.py")
        tree = ast.parse(alternative, filename="solver.py")
    except SyntaxError as exc:
        raise ReplacementRejected(f"alternative is not valid Python: {exc.msg}") from exc
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "transform"
               for node in ast.walk(tree)):
        raise ReplacementRejected("alternative does not define transform")
    if ast.dump(primary_tree, include_attributes=False) == ast.dump(tree, include_attributes=False):
        raise ReplacementRejected("alternative is identical or formatting-only")
    return AppliedReplacement(
        source=alternative,
        primary_sha256=hashlib.sha256(primary_source.encode()).hexdigest(),
        alternative_sha256=hashlib.sha256(alternative.encode()).hexdigest(),
        response_characters=len(response),
    )
