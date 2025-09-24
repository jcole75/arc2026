"""Utility wrappers for executing shell commands."""

from __future__ import annotations

import shlex
import subprocess
from typing import Iterable, List, Optional


class CommandError(RuntimeError):
    def __init__(self, message: str, *, stdout: str | None = None, stderr: str | None = None) -> None:
        super().__init__(message)
        self.stdout = stdout or ""
        self.stderr = stderr or ""


def run(
    command: Iterable[str],
    *,
    cwd: Optional[str] = None,
    dry_run: bool = False,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd_list: List[str] = list(command)
    if dry_run:
        print("[dry-run]", " ".join(shlex.quote(part) for part in cmd_list))
        return subprocess.CompletedProcess(cmd_list, returncode=0, stdout="", stderr="")
    try:
        result = subprocess.run(
            cmd_list,
            check=False,
            cwd=cwd,
            capture_output=capture_output,
            text=capture_output,
        )
    except FileNotFoundError as exc:
        raise CommandError(
            f"Command not found: {cmd_list[0]}",
        ) from exc
    if result.returncode != 0:
        raise CommandError(
            f"Command failed with code {result.returncode}: {' '.join(cmd_list)}",
            stdout=getattr(result, "stdout", "") or "",
            stderr=getattr(result, "stderr", "") or "",
        )
    return result
