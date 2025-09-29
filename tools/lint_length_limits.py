#!/usr/bin/env python3
"""Validate module and function length constraints for the project."""
from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable, Iterator

try:  # Python 3.11+
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass(frozen=True)
class LengthConfig:
    max_function_lines: int
    max_module_lines: int
    src_roots: list[str]
    extend_exclude: list[str]


@dataclass(frozen=True)
class Violation:
    path: Path
    message: str
    lineno: int


def load_config(pyproject_path: Path) -> LengthConfig:
    config_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    tool_section = config_data.get("tool", {})  # type: ignore[assignment]

    ruff_config = tool_section.get("ruff", {})  # type: ignore[assignment]
    src_roots = list(map(str, ruff_config.get("src", ["src"])))
    extend_exclude = list(map(str, ruff_config.get("extend-exclude", [])))

    arc_config = (
        tool_section.get("arc", {})  # type: ignore[assignment]
        .get("lint-lengths", {})
    )
    max_function_lines = int(arc_config.get("max-function-lines", 120))
    max_module_lines = int(arc_config.get("max-module-lines", 800))

    return LengthConfig(
        max_function_lines=max_function_lines,
        max_module_lines=max_module_lines,
        src_roots=src_roots,
        extend_exclude=extend_exclude,
    )


def should_skip(path: Path, root: Path, patterns: Iterable[str]) -> bool:
    if not patterns:
        return False
    rel = path.relative_to(root)
    rel_str = rel.as_posix()
    for pattern in patterns:
        if "*" in pattern or "?" in pattern or "[" in pattern:
            if fnmatch(rel_str, pattern):
                return True
        else:
            # Treat as top-level directory or exact path
            parts = pattern.strip("/").split("/")
            rel_parts = rel.parts
            if len(parts) <= len(rel_parts) and tuple(parts) == rel_parts[: len(parts)]:
                return True
            if rel_str == pattern.strip("/"):
                return True
    return False


def iter_python_files(root: Path, config: LengthConfig) -> Iterator[Path]:
    seen: set[Path] = set()
    for src_root in config.src_roots:
        candidate = (root / src_root).resolve()
        if not candidate.exists():
            continue
        for path in candidate.rglob("*.py"):
            if path in seen:
                continue
            if should_skip(path, root, config.extend_exclude):
                continue
            seen.add(path)
            yield path


def collect_function_violations(path: Path, max_lines: int) -> Iterator[Violation]:
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:  # pragma: no cover - surfacing error is enough
        yield Violation(path, f"Unable to parse module ({exc.msg})", exc.lineno or 1)
        return

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.end_lineno is None or node.lineno is None:
                continue
            length = node.end_lineno - node.lineno + 1
            if length > max_lines:
                name = getattr(node, "name", "<lambda>")
                yield Violation(
                    path=path,
                    message=(
                        f"Function '{name}' spans {length} lines (max {max_lines} lines)"
                    ),
                    lineno=node.lineno,
                )


def collect_module_violation(path: Path, max_lines: int) -> Iterator[Violation]:
    try:
        total_lines = sum(1 for _ in path.open(encoding="utf-8"))
    except UnicodeDecodeError:
        return
    if total_lines > max_lines:
        yield Violation(
            path=path,
            message=f"Module has {total_lines} lines (max {max_lines} lines)",
            lineno=1,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Python module and function lengths")
    parser.add_argument(
        "--pyproject",
        default="pyproject.toml",
        help="Path to the project's pyproject.toml",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with error if configuration file is missing",
    )
    args = parser.parse_args(argv)

    pyproject_path = Path(args.pyproject)
    if not pyproject_path.exists():
        if args.strict:
            parser.error(f"Configuration file '{pyproject_path}' not found")
        return 0

    config = load_config(pyproject_path)
    root = pyproject_path.parent.resolve()

    violations: list[Violation] = []
    for file_path in iter_python_files(root, config):
        violations.extend(collect_module_violation(file_path, config.max_module_lines))
        violations.extend(collect_function_violations(file_path, config.max_function_lines))

    if violations:
        for violation in sorted(violations, key=lambda v: (str(v.path), v.lineno)):
            rel_path = violation.path.relative_to(root)
            print(f"{rel_path}:{violation.lineno}: {violation.message}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
