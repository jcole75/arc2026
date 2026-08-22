"""Guard against Bash's same-statement ``local`` expansion trap."""

from __future__ import annotations

import re
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _dependent_local_assignments(path: Path) -> list[str]:
    failures: list[str] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        statement = line.strip()
        if not statement.startswith("local "):
            continue
        assignments = shlex.split(statement.removeprefix("local "))
        names_seen: set[str] = set()
        for assignment in assignments:
            if "=" not in assignment:
                continue
            name, value = assignment.split("=", 1)
            references = set(
                re.findall(r"\$(?:\{)?([A-Za-z_][A-Za-z0-9_]*)", value)
            )
            if dependencies := references & names_seen:
                failures.append(
                    f"{path.name}:{line_number}: {statement} "
                    f"depends on {sorted(dependencies)}"
                )
            names_seen.add(name)
    return failures


def test_launchers_do_not_use_dependent_same_statement_locals() -> None:
    failures = [
        failure
        for path in sorted((ROOT / "scripts").glob("*.sh"))
        for failure in _dependent_local_assignments(path)
    ]
    assert not failures, "\n" + "\n".join(failures)
