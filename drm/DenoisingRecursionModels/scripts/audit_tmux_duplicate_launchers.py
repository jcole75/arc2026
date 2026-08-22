#!/usr/bin/env python3
"""Detect duplicate persistent launchers from ``tmux list-panes`` output."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Iterable


REPO_PATTERN = re.compile(
    r"/lambda/nfs/east-3/arc2026-drm/(repo_[^ /'\"]+)"
)
LAUNCHER_PATTERN = re.compile(r"(?:scripts/|/scripts/)(run_[^ /'\"]+\.sh)")


def audit_lines(lines: Iterable[str]) -> dict[str, object]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    parsed_sessions = 0
    for raw in lines:
        line = raw.rstrip("\n")
        if not line:
            continue
        separator = "\t" if "\t" in line else "\\t"
        fields = line.split(separator, 1)
        if len(fields) != 2:
            raise ValueError("each tmux row must be session<TAB>start-command")
        session, command = fields
        repos = REPO_PATTERN.findall(command)
        launchers = LAUNCHER_PATTERN.findall(command)
        if not repos or not launchers:
            continue
        parsed_sessions += 1
        groups[(repos[0], launchers[0])].append(session)

    duplicates = [
        {
            "repo": repo,
            "launcher": launcher,
            "sessions": sorted(sessions),
        }
        for (repo, launcher), sessions in sorted(groups.items())
        if len(sessions) > 1
    ]
    return {
        "schema_version": 1,
        "parsed_launcher_sessions": parsed_sessions,
        "unique_checkout_launcher_pairs": len(groups),
        "duplicate_pair_count": len(duplicates),
        "duplicates": duplicates,
        "status": "pass" if not duplicates else "fail",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_lines(args.input.read_text(encoding="utf-8").splitlines())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
