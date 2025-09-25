"""Utility wrappers for executing shell commands."""

from __future__ import annotations

import shlex
import subprocess
from typing import Iterable, List, Optional


def _format_command(parts: Iterable[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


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
    stream_output: bool = True,
    echo: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd_list: List[str] = list(command)
    if echo:
        print(f"$ {_format_command(cmd_list)}")
    if dry_run:
        return subprocess.CompletedProcess(cmd_list, returncode=0, stdout="", stderr="")

    stdout_chunks: List[str] = []
    try:
        process = subprocess.Popen(
            cmd_list,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Command not found: {cmd_list[0]}") from exc

    assert process.stdout is not None
    try:
        for line in iter(process.stdout.readline, ""):
            if capture_output:
                stdout_chunks.append(line)
            if stream_output:
                print(line, end="")
    finally:
        process.stdout.close()

    return_code = process.wait()
    stdout_text = "".join(stdout_chunks) if capture_output else ""
    if return_code != 0:
        raise CommandError(
            f"Command failed with code {return_code}: {_format_command(cmd_list)}",
            stdout=stdout_text,
            stderr="",
        )
    return subprocess.CompletedProcess(cmd_list, returncode=return_code, stdout=stdout_text, stderr="")
