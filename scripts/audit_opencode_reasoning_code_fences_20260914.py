"""Offline, training-only replay of code fenced in one OpenCode scratch session.

This is an audit tool, not a solver component. It never loads or executes test
inputs and does not modify the original scratch tree.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sqlite3
import subprocess
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.modules.opencode_reasoning_candidates import disposable_database


FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
TRANSFORM = re.compile(r"(?m)^def transform\s*\(")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def candidates(database: Path) -> list[dict]:
    if not database.is_file():
        raise FileNotFoundError(database)
    result = []
    with disposable_database(database) as connection:
        rows = connection.execute(
            "SELECT id, time_created, time_updated, data FROM part ORDER BY time_created, id"
        )
        for part_id, created, updated, raw in rows:
            part = json.loads(raw)
            if part.get("type") != "reasoning":
                continue
            for index, code in enumerate(FENCE.findall(part.get("text") or "")):
                if not TRANSFORM.search(code):
                    continue
                parse_error = None
                try:
                    ast.parse(code)
                except SyntaxError as exc:
                    parse_error = f"{type(exc).__name__}: {exc}"
                result.append({
                    "part_id": part_id,
                    "fence_index": index,
                    "part_created_unix": created / 1000,
                    "part_updated_unix": updated / 1000,
                    "source_sha256": sha(code.encode()),
                    "source_characters": len(code),
                    "parse_error": parse_error,
                    "source": code,
                })
    return result


def training_replay(scratch: Path, source: str) -> dict:
    data = json.loads((scratch / "arc_data.json").read_text())
    if not isinstance(data.get("train"), list) or not data["train"]:
        raise ValueError("missing training pairs")
    if not (scratch / "tests.py").is_file():
        raise FileNotFoundError(scratch / "tests.py")
    with tempfile.TemporaryDirectory(prefix="opencode-reasoning-audit-") as temp:
        workspace = Path(temp)
        (workspace / "solver.py").write_text(source)
        (workspace / "tests.py").write_bytes((scratch / "tests.py").read_bytes())
        (workspace / "arc_data.json").write_text(json.dumps({"train": data["train"]}))
        command = [
            "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-user",
            "--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc", "/etc",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--dir", "/workspace", "--bind", str(workspace), "/workspace",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "LANG", "C.UTF-8",
            "--chdir", "/workspace", "/usr/bin/python3", "tests.py",
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
            return {"exit_code": completed.returncode, "stdout": completed.stdout[:8000],
                    "stderr": completed.stderr[:8000], "training_only": True,
                    "train_pair_count": len(data["train"]), "tests_sha256": sha((scratch / "tests.py").read_bytes())}
        except subprocess.TimeoutExpired:
            return {"exit_code": None, "error": "20-second sandbox timeout", "training_only": True,
                    "train_pair_count": len(data["train"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    db = scratch / ".local/share/opencode/opencode.db"
    entries = candidates(db)
    for entry in entries:
        source = entry.pop("source")
        if entry["parse_error"] is None and len(source) <= 200_000:
            entry["training_replay"] = training_replay(scratch, source)
        else:
            entry["training_replay"] = {"skipped": "parse error or source above 200k characters"}
    receipt = {"schema": "opencode-reasoning-code-fence-training-replay-v1",
               "scratch": str(scratch), "database_sha256": sha(db.read_bytes()),
               "database_wal_sha256": sha((db.parent / "opencode.db-wal").read_bytes())
               if (db.parent / "opencode.db-wal").exists() else None,
               "candidates": entries,
               "note": "Offline audit only. Tests receive training pairs only; no query is executed."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"candidate_count": len(entries),
                      "training_passes": sum(e.get("training_replay", {}).get("exit_code") == 0 for e in entries),
                      "receipt": str(args.out)}))


if __name__ == "__main__":
    main()
