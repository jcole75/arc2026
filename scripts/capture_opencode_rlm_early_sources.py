#!/usr/bin/env python3
"""Capture early executable OpenCode candidates without publishing predictions.

The full120 RLM evaluator only publishes ``submission.json`` after a whole
task returns.  This collector preserves the intermediate ``solver.py`` files
that can otherwise disappear when a live workspace is replaced.  It is a
read-only SSH collector: it never writes on the remote host, never reads test
inputs or query outputs, and never scores or executes a query candidate.

When the frozen training-only verifier is available, a copied candidate is
checked in a fresh bubblewrap fixture containing only ``solver.py``, the
training pairs, and the unchanged verifier.  A passed check is diagnostic
metadata; the candidate remains explicitly ``early_source_candidate`` and is
never treated as a submission or prediction checkpoint.
"""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import sqlite3
import subprocess
import tempfile
import time
from typing import Any


DEFAULT_RUN_ID = "opencode_rlm_public_eval120_uncapped_20260907"
DEFAULT_CONTROL_ROOT = Path("eval_out") / DEFAULT_RUN_ID
DEFAULT_SOURCE_ROOT = Path("/media/jcole75/8T/arc2026-runs") / DEFAULT_RUN_ID
DEFAULT_ARCHIVE_ROOT = DEFAULT_SOURCE_ROOT / "early_source_candidates"
DEFAULT_REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + DEFAULT_RUN_ID
DEFAULT_SSH_HOST = "ubuntu@192.222.56.189"
DEFAULT_SSH_KEY = "/home/jcole75/.ssh/tpu_key"
TASK_ID_RE = re.compile(r"^[0-9a-f]{8}$")
MAX_SOURCE_BYTES = 200_000


class CaptureError(RuntimeError):
    """A source candidate cannot be captured under the immutable contract."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(unix: float | None = None) -> str:
    value = time.time() if unix is None else float(unix)
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _read_json_stable(path: Path) -> tuple[Any, str] | None:
    try:
        raw1 = path.read_bytes()
        value = json.loads(raw1.decode("utf-8"))
        raw2 = path.read_bytes()
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if raw1 != raw2:
        return None
    return value, _sha256(raw1)


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_immutable(path: Path, data: bytes) -> Path:
    """Publish a complete new file without exposing a partial final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise CaptureError(f"immutable collision: {path}")
        return path
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise CaptureError(f"immutable collision: {path}")
        else:
            _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def _publish_json(path: Path, value: Any) -> Path:
    return _publish_immutable(path, _json_bytes(value))


def _safe_child(root: Path, relative: str) -> Path | None:
    """Resolve a path while rejecting symlinked parents and escapes."""
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    if not root.exists() or root.is_symlink() or not root.is_dir():
        return None
    try:
        root_real = root.resolve()
    except OSError:
        return None
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return None
        if current.exists():
            try:
                current.resolve().relative_to(root_real)
            except (OSError, ValueError):
                return None
    return current


def _is_nonstub_source(source: str) -> bool:
    return bool(source and "def transform" in source and "NotImplementedError" not in source)


def _source_syntax(source: str) -> tuple[bool, str | None]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == "transform" for node in tree.body):
        return False, "solver.py has no top-level transform function"
    return True, None


def _training_fixture(challenges: dict[str, Any], task_id: str) -> dict[str, Any] | None:
    """Keep only the frozen training input/output pairs; never copy test data."""
    task = challenges.get(task_id)
    if not isinstance(task, dict) or not isinstance(task.get("train"), list):
        return None
    train: list[dict[str, Any]] = []
    for pair in task["train"]:
        if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
            return None
        # Explicitly select the two training fields.  This prevents accidental
        # propagation of a future test/test_input/solution key in the bundle.
        train.append({"input": pair["input"], "output": pair["output"]})
    return {"train": train}


def _load_frozen_verifier(control_root: Path) -> tuple[str, str, str] | None:
    """Extract the exact verifier literal from the frozen generation bundle."""
    candidates = (
        (control_root / "bundle/scripts/eval_opencode_precommit_reconcile_arc2.py",
         "DETAILED_TRAIN_ONLY_TESTS"),
        (control_root / "bundle/src/modules/opencode_arc_runner.py", "TESTS_TEMPLATE"),
    )
    for path, wanted in candidates:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == wanted
                       for target in node.targets):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, str):
                return value, _sha256(value.encode("utf-8")), wanted
    return None


def _limit_verifier_process() -> None:
    """Apply conservative limits before running untrusted teacher source."""
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024,
                                                1024 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024,
                                                  16 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except (OSError, ValueError):
        # Bubblewrap isolation and the parent timeout remain mandatory.  Some
        # kernels reject one optional rlimit; that does not justify an
        # unsandboxed fallback.
        pass


def _run_isolated_training_verifier(
    source: str,
    training: dict[str, Any],
    verifier_source: tuple[str, str, str] | None,
    archive_root: Path,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run the frozen verifier in a read-only, networkless fixture.

    There is deliberately no unsandboxed fallback.  The fixture contains no
    test inputs, and the result is diagnostic metadata only.
    """
    if verifier_source is None:
        return {"status": "unavailable", "isolated": False,
                "reason": "frozen training verifier unavailable"}
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return {"status": "unavailable", "isolated": False,
                "reason": "bubblewrap unavailable; refused unsandboxed execution"}
    verifier, verifier_sha, verifier_name = verifier_source
    if set(training) != {"train"}:
        return {"status": "unavailable", "isolated": False,
                "reason": "training fixture contains non-training keys"}
    fixture_parent = archive_root / ".verification"
    fixture_parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="candidate-", dir=fixture_parent) as name:
            fixture = Path(name)
            (fixture / "solver.py").write_text(source, encoding="utf-8")
            (fixture / "arc_data.json").write_bytes(_json_bytes(training))
            (fixture / "tests.py").write_text(verifier, encoding="utf-8")
            command = [
                bwrap, "--die-with-parent", "--new-session", "--unshare-net",
                "--ro-bind", str(fixture), "/work",
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/lib", "/lib",
                "--ro-bind", "/lib64", "/lib64",
                "--ro-bind", "/etc", "/etc",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--chdir", "/work", "/usr/bin/python3", "tests.py",
            ]
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": "/tmp",
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "LC_ALL": "C",
            }
            started = time.monotonic()
            try:
                completed = subprocess.run(
                    command,
                    cwd="/",
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=max(1.0, float(timeout_seconds)),
                    check=False,
                    preexec_fn=_limit_verifier_process,
                )
            except subprocess.TimeoutExpired:
                return {
                    "status": "timed_out", "isolated": True,
                    "verifier_sha256": verifier_sha, "verifier_name": verifier_name,
                    "training_pair_count": len(training["train"]),
                }
            stdout = completed.stdout[:8192]
            stderr = completed.stderr[:8192]
            passed_marker = (b"TRAINING_ONLY_VERIFICATION=true" in stdout
                             and b"No test input" in stdout)
            return {
                "status": "passed" if completed.returncode == 0 and passed_marker else "failed",
                "isolated": True,
                "returncode": completed.returncode,
                "duration_seconds": round(time.monotonic() - started, 3),
                "verifier_sha256": verifier_sha,
                "verifier_name": verifier_name,
                "training_pair_count": len(training["train"]),
                "stdout_sha256": _sha256(stdout),
                "stderr_sha256": _sha256(stderr),
            }
    except OSError as exc:
        return {"status": "unavailable", "isolated": False,
                "reason": f"bubblewrap invocation failed: {type(exc).__name__}"}


def _known_hashes(archive_root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    candidates = archive_root / "candidates"
    if not candidates.is_dir():
        return result
    for task_dir in candidates.iterdir():
        if not task_dir.is_dir() or not TASK_ID_RE.fullmatch(task_dir.name):
            continue
        hashes: set[str] = set()
        for marker in task_dir.glob("*.COMPLETE.json"):
            pair = _read_json_stable(marker)
            if not pair or not isinstance(pair[0], dict) or pair[0].get("status") != "complete":
                continue
            source_sha = str(pair[0].get("source_sha256") or "")
            if re.fullmatch(r"[0-9a-f]{64}", source_sha) and _candidate_complete(task_dir, source_sha):
                hashes.add(source_sha)
        if hashes:
            result[task_dir.name] = hashes
    return result


def _candidate_complete(task_dir: Path, source_sha: str) -> bool:
    source = task_dir / f"{source_sha}.solver.py"
    receipt = task_dir / f"{source_sha}.receipt.json"
    marker = task_dir / f"{source_sha}.COMPLETE.json"
    if any(path.is_symlink() or not path.is_file() for path in (source, receipt, marker)):
        return False
    try:
        source_data = source.read_bytes()
        receipt_data = receipt.read_bytes()
        marker_value = json.loads(marker.read_text(encoding="utf-8"))
        receipt_value = json.loads(receipt_data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return False
    return (
        _sha256(source_data) == source_sha
        and isinstance(receipt_value, dict)
        and receipt_value.get("status") == "complete"
        and receipt_value.get("source_sha256") == source_sha
        and receipt_value.get("query_execution_performed") is False
        and receipt_value.get("query_labels_or_solutions_copied") is False
        and isinstance(marker_value, dict)
        and marker_value.get("status") == "complete"
        and marker_value.get("source_sha256") == source_sha
        and marker_value.get("receipt_sha256") == _sha256(receipt_data)
    )


_REMOTE_SCAN_SOURCE = r'''import base64, hashlib, json, os, re, sqlite3, stat, time
from pathlib import Path
REQUEST = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
TASK_RE = re.compile(r"^[0-9a-f]{8}$")
MAX_BYTES = int(REQUEST.get("max_source_bytes", 200000))
def digest(value): return hashlib.sha256(value).hexdigest()
def safe_child(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or root.is_symlink() or not root.is_dir(): return None
    try: root_real = root.resolve()
    except OSError: return None
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink(): return None
        if current.exists():
            try: current.resolve().relative_to(root_real)
            except (OSError, ValueError): return None
    return current
def stat_view(st):
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
def stable_bytes(path):
    for _ in range(3):
        try:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or path.is_symlink() or before.st_size > MAX_BYTES: return None
            fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                opened = os.fstat(fd)
                if stat_view(opened) != stat_view(before): continue
                chunks = []
                while True:
                    block = os.read(fd, 1024 * 1024)
                    if not block: break
                    chunks.append(block)
                data = b"".join(chunks)
            finally: os.close(fd)
            after = path.lstat()
            if stat_view(after) == stat_view(before) and len(data) == before.st_size:
                return data, stat_view(after)
        except (OSError, ValueError):
            continue
    return None
def session_ids(task_dir):
    db = safe_child(task_dir, ".local/share/opencode/opencode.db")
    if db is None or not db.is_file() or db.is_symlink(): return [], "unavailable"
    try:
        con = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True, timeout=2)
        con.execute("PRAGMA query_only=ON")
        rows = con.execute("SELECT id FROM session ORDER BY id").fetchall()
        con.close()
        return [str(row[0]) for row in rows if isinstance(row[0], str) and row[0].startswith("ses_")], "read_only"
    except Exception:
        try: con.close()
        except Exception: pass
        return [], "unavailable"
def records_metadata(path, task_ids, expected_counts, observed_unix):
    """Read only terminality metadata; never return a records row."""
    unknown = {task_id: {"status": "unknown", "terminal": None,
                         "expected_test_count": expected_counts.get(task_id),
                         "observed_test_indices": []}
               for task_id in task_ids}
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or path.is_symlink():
            return {"status": "unknown", "reason": "records file unavailable",
                    "observed_unix": observed_unix, "tasks": unknown}
        raw = path.read_bytes()
        after = path.lstat()
        if stat_view(after) != stat_view(before):
            return {"status": "unknown", "reason": "records file changed during read",
                    "observed_unix": observed_unix, "tasks": unknown}
        payload = json.loads(raw.decode("utf-8"))
        rows = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return {"status": "unknown", "reason": "records list unavailable",
                    "observed_unix": observed_unix, "tasks": unknown,
                    "records_stat": stat_view(after)}
        seen = {task_id: set() for task_id in task_ids}
        for row in rows:
            if not isinstance(row, dict):
                continue
            task_id = str(row.get("task_id") or "")
            index = row.get("test_index")
            expected = expected_counts.get(task_id)
            if (task_id in seen and isinstance(index, int) and
                    not isinstance(index, bool) and expected is not None and
                    0 <= index < expected):
                seen[task_id].add(index)
        tasks = {}
        for task_id in task_ids:
            expected = expected_counts.get(task_id)
            indices = sorted(seen[task_id])
            terminal = (expected is not None and expected > 0 and
                        len(indices) == expected)
            tasks[task_id] = {"status": "complete" if terminal else "incomplete",
                              "terminal": bool(terminal),
                              "expected_test_count": expected,
                              "observed_test_indices": indices}
        return {"status": "available", "observed_unix": observed_unix,
                "records_stat": stat_view(after), "tasks": tasks}
    except Exception as exc:
        return {"status": "unknown", "reason": type(exc).__name__,
                "observed_unix": observed_unix, "tasks": unknown}
def main():
    root = Path(REQUEST["scratch_root"])
    if root.is_symlink() or not root.is_dir(): raise RuntimeError("scratch root missing or symlinked")
    task_ids = [str(x) for x in REQUEST.get("task_ids", []) if TASK_RE.fullmatch(str(x))]
    known = {str(k): set(str(x) for x in v) for k, v in (REQUEST.get("known_hashes") or {}).items()}
    expected_counts = {str(k): int(v) for k, v in
                       (REQUEST.get("expected_query_counts") or {}).items()
                       if TASK_RE.fullmatch(str(k)) and isinstance(v, int) and v >= 0}
    result = []
    scan_time = time.time()
    records_info = records_metadata(Path(REQUEST["records_path"]), task_ids,
                                    expected_counts, scan_time)
    for task_id in task_ids:
        task_dir = safe_child(root, "scratch_" + task_id)
        if task_dir is None or not task_dir.is_dir(): continue
        solver = safe_child(task_dir, "solver.py")
        if solver is None: continue
        stable = stable_bytes(solver)
        if stable is None: continue
        data, stat_info = stable
        if b"def transform" not in data or b"NotImplementedError" in data: continue
        source_sha = digest(data)
        item = {"task_id": task_id, "source_sha256": source_sha,
                "source_bytes": len(data), "remote_path": str(solver),
                "remote_observed_unix": scan_time, "remote_stat": stat_info,
                "session_ids": [], "session_status": "unavailable"}
        item["remote_records_metadata"] = (records_info.get("tasks") or {}).get(
            task_id, {"status": "unknown", "terminal": None,
                      "expected_test_count": expected_counts.get(task_id),
                      "observed_test_indices": []})
        item["remote_records_metadata_observed_unix"] = records_info.get("observed_unix")
        if source_sha not in known.get(task_id, set()):
            item["source_b64"] = base64.b64encode(data).decode("ascii")
        item["session_ids"], item["session_status"] = session_ids(task_dir)
        result.append(item)
    print(json.dumps({"ok": True, "records_metadata": records_info,
                      "candidates": result}, separators=(",", ":")))
try: main()
except Exception as exc:
    print(json.dumps({"ok": False, "error": type(exc).__name__ + ": " + str(exc)}, separators=(",", ":")))
    raise SystemExit(1)
'''


def _remote_scan(
    ssh_host: str,
    ssh_key: str,
    remote_root: str,
    task_ids: list[str],
    known_hashes: dict[str, set[str]],
    expected_query_counts: dict[str, int] | None = None,
    timeout_seconds: float = 180.0,
) -> list[dict[str, Any]]:
    request = {
        "scratch_root": remote_root.rstrip("/") + "/pilot/scratch",
        "task_ids": task_ids,
        "known_hashes": {key: sorted(value) for key, value in known_hashes.items()},
        "expected_query_counts": {str(key): int(value) for key, value in
                                   (expected_query_counts or {}).items()},
        "records_path": remote_root.rstrip("/") + "/pilot/records.json",
        "max_source_bytes": MAX_SOURCE_BYTES,
    }
    encoded = base64.b64encode(_json_bytes(request)).decode("ascii")
    source = _REMOTE_SCAN_SOURCE.replace("__PAYLOAD__", encoded)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if ssh_key:
        command += ["-i", ssh_key]
    command += [ssh_host, "python3", "-"]
    completed = subprocess.run(command, input=source.encode("utf-8"),
                               capture_output=True, timeout=timeout_seconds,
                               check=False)
    try:
        response = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        stderr = completed.stderr.decode("utf-8", "replace")[-1000:]
        raise CaptureError(f"remote scan protocol failed: {exc}; stderr={stderr}") from exc
    if not response.get("ok"):
        raise CaptureError(str(response.get("error") or "remote scan failed"))
    candidates = response.get("candidates") or []
    if not isinstance(candidates, list):
        raise CaptureError("remote scan candidates is not a list")
    records_info = response.get("records_metadata")
    if not isinstance(records_info, dict):
        records_info = {"status": "unknown", "tasks": {}}
    records_tasks = records_info.get("tasks")
    if not isinstance(records_tasks, dict):
        records_tasks = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("task_id") or "")
        metadata = records_tasks.get(task_id)
        if not isinstance(metadata, dict):
            metadata = {"status": "unknown", "terminal": None,
                        "expected_test_count": (expected_query_counts or {}).get(task_id),
                        "observed_test_indices": []}
        # Keep the provenance metadata separate from source payloads.  It is
        # restricted to task IDs, test-index coverage and completion state.
        item["_remote_records_metadata"] = metadata
        item["_remote_records_metadata_observed_unix"] = records_info.get("observed_unix")
        if item.get("source_b64"):
            try:
                item["source_bytes_data"] = base64.b64decode(item.pop("source_b64"), validate=True)
            except (ValueError, TypeError):
                raise CaptureError("remote source payload is not valid base64")
    return [item for item in candidates if isinstance(item, dict)]


def _timing_metadata(
    item: dict[str, Any],
    remote_records_state: dict[str, Any] | None,
) -> tuple[dict[str, Any], bool | None, str, str]:
    """Normalize scan-time remote records metadata for a candidate.

    The explicit ``unknown`` path is important for already-captured sources:
    a later scan can report current records coverage, but cannot rewrite the
    historical receipt or infer when that source was generated.
    """
    remote_metadata = remote_records_state
    if remote_metadata is None:
        remote_metadata = item.get("_remote_records_metadata")
    if not isinstance(remote_metadata, dict):
        remote_metadata = {"status": "unknown", "terminal": None,
                           "expected_test_count": None,
                           "observed_test_indices": []}
    remote_terminal = remote_metadata.get("terminal")
    if not isinstance(remote_terminal, bool):
        remote_terminal = None
    remote_status = str(remote_metadata.get("status") or "unknown")
    timing_class = ({"complete": "remote_records_complete_at_observation",
                     "incomplete": "remote_records_incomplete_at_observation"}
                    .get(remote_status, "unknown_remote_records_state"))
    return remote_metadata, remote_terminal, remote_status, timing_class


def _capture_candidate(
    item: dict[str, Any],
    *,
    run_id: str,
    archive_root: Path,
    challenges: dict[str, Any],
    verifier_source: tuple[str, str, str] | None,
    records_state: dict[str, Any],
    remote_records_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = str(item.get("task_id") or "")
    if not TASK_ID_RE.fullmatch(task_id):
        raise CaptureError("invalid task ID")
    remote_metadata, remote_terminal, remote_status, timing_class = _timing_metadata(
        item, remote_records_state)
    data = item.get("source_bytes_data")
    if not isinstance(data, bytes) or not data:
        return {
            "task_id": task_id,
            "status": "seen",
            "reason": "candidate already captured",
            "source_sha256": item.get("source_sha256"),
            "remote_records_terminal_at_observation": remote_terminal,
            "remote_records_metadata_status": remote_status,
            "remote_records_metadata_observed_unix": item.get(
                "_remote_records_metadata_observed_unix"),
            "timing_evidence_class": timing_class,
        }
    if len(data) > MAX_SOURCE_BYTES or _sha256(data) != str(item.get("source_sha256")):
        raise CaptureError("source hash/size mismatch")
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError:
        source = ""
    syntax_ok, syntax_error = _source_syntax(source) if source else (False, "source is not UTF-8")
    training = _training_fixture(challenges, task_id)
    verification = {"status": "unavailable", "isolated": False,
                     "reason": "source syntax or training fixture unavailable"}
    if syntax_ok and training is not None:
        verification = _run_isolated_training_verifier(
            source, training, verifier_source, archive_root)
    observed_unix = time.time()
    source_sha = str(item["source_sha256"])
    task_dir = archive_root / "candidates" / task_id
    source_path = task_dir / f"{source_sha}.solver.py"
    receipt_path = task_dir / f"{source_sha}.receipt.json"
    marker_path = task_dir / f"{source_sha}.COMPLETE.json"
    if _candidate_complete(task_dir, source_sha):
        return {"task_id": task_id, "status": "skipped", "source_sha256": source_sha}
    _publish_immutable(source_path, data)
    receipt = {
        "schema": "opencode-rlm-early-source-candidate-v1",
        "status": "complete",
        "candidate_status": "early_source_candidate",
        "run_id": run_id,
        "task_id": task_id,
        "source_sha256": source_sha,
        "source_bytes": len(data),
        "source_path": source_path.relative_to(archive_root).as_posix(),
        "source_syntax_valid": syntax_ok,
        "source_syntax_error": syntax_error,
        "remote_path": item.get("remote_path"),
        "remote_observed_unix": item.get("remote_observed_unix"),
        "remote_observed_utc": (_utc(float(item["remote_observed_unix"]))
                                if item.get("remote_observed_unix") is not None else None),
        "remote_stat": item.get("remote_stat"),
        "observed_unix": observed_unix,
        "observed_utc": _utc(observed_unix),
        "session_ids": sorted(str(x) for x in item.get("session_ids") or []
                               if str(x).startswith("ses_")),
        "session_status": item.get("session_status", "unavailable"),
        "training_verification": verification,
        # This is now populated only from the same remote scan as the source
        # bytes.  A missing value is explicitly unknown; the old local-only
        # field is retained below for historical diagnostics.
        "records_terminal_at_observation": remote_terminal,
        "records_terminality_source": ("remote_records_metadata"
                                        if remote_terminal is not None else "unknown"),
        "remote_records_metadata_status": remote_status,
        "remote_records_metadata_observed_unix": item.get(
            "_remote_records_metadata_observed_unix"),
        "remote_records_expected_test_count": remote_metadata.get(
            "expected_test_count"),
        "remote_records_observed_test_indices": remote_metadata.get(
            "observed_test_indices") if isinstance(
                remote_metadata.get("observed_test_indices"), list) else [],
        "local_records_terminal_at_observation": (
            bool(records_state[task_id]) if task_id in records_state else None),
        "timing_evidence_class": timing_class,
        "preterminal_generation_proven": False,
        # This artifact is intentionally not a candidate prediction or score.
        "prediction_available": False,
        "prediction_checkpoint": False,
        "score_published": False,
        "query_execution_performed": False,
        "query_inputs_copied": False,
        "query_labels_or_solutions_copied": False,
        "label_safe_namespace": "source_and_training_fixture_only",
    }
    receipt_data = _json_bytes(receipt)
    _publish_immutable(receipt_path, receipt_data)
    marker = {
        "schema": "opencode-rlm-early-source-complete-v1",
        "status": "complete",
        "task_id": task_id,
        "source_sha256": source_sha,
        "receipt_path": receipt_path.relative_to(archive_root).as_posix(),
        "receipt_sha256": _sha256(receipt_data),
        "completed_utc": _utc(),
    }
    _publish_json(marker_path, marker)
    if not _candidate_complete(task_dir, source_sha):
        raise CaptureError("candidate publication failed final integrity check")
    return {
        "task_id": task_id,
        "status": "captured",
        "source_sha256": source_sha,
        "training_status": verification.get("status"),
        "observed_utc": receipt["observed_utc"],
        "remote_records_terminal_at_observation": remote_terminal,
        "timing_evidence_class": timing_class,
    }


def _write_index(archive_root: Path, run_id: str, results: list[dict[str, Any]],
                 source_state: str, error: str | None = None) -> None:
    candidates: list[dict[str, Any]] = []
    for task_dir in sorted((archive_root / "candidates").glob("*") if
                           (archive_root / "candidates").is_dir() else []):
        if not task_dir.is_dir() or not TASK_ID_RE.fullmatch(task_dir.name):
            continue
        for marker in sorted(task_dir.glob("*.COMPLETE.json")):
            pair = _read_json_stable(marker)
            if not pair or not isinstance(pair[0], dict):
                continue
            value = pair[0]
            candidates.append({
                "task_id": task_dir.name,
                "source_sha256": value.get("source_sha256"),
                "marker_path": marker.relative_to(archive_root).as_posix(),
                "status": value.get("status"),
            })
    index = {
        "schema": "opencode-rlm-early-source-index-v1",
        "run_id": run_id,
        "generated_utc": _utc(),
        "source_state": source_state,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "last_scan_results": results,
        "query_execution_performed": False,
        "query_labels_or_solutions_copied": False,
    }
    if error:
        index["last_error"] = error
    target = archive_root / "RUN_INDEX.json"
    archive_root.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".RUN_INDEX.", suffix=".tmp", dir=archive_root)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_json_bytes(index)); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary_name, target)
        _fsync_directory(archive_root)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _load_inputs(control_root: Path, task_ids: list[str] | None) -> tuple[
    str, dict[str, Any], dict[str, Any], list[str], str, tuple[str, str, str] | None
]:
    policy_pair = _read_json_stable(control_root / "DISTILLATION_RETENTION_POLICY.json")
    challenges_pair = _read_json_stable(control_root / "bundle/challenges.json")
    if not policy_pair or not challenges_pair:
        raise CaptureError("retention policy or frozen challenges unavailable/changing")
    policy, _ = policy_pair
    challenges, challenge_sha = challenges_pair
    if not isinstance(policy, dict) or not isinstance(challenges, dict):
        raise CaptureError("policy/challenges shape is invalid")
    allowed = [str(x) for x in (policy.get("archive_task_ids") or challenges)]
    if task_ids:
        requested = [str(x) for x in task_ids]
        missing = sorted(set(requested) - set(allowed))
        if missing:
            raise CaptureError("requested tasks outside retention policy: " + ",".join(missing))
        allowed = [x for x in allowed if x in set(requested)]
    allowed = [x for x in allowed if TASK_ID_RE.fullmatch(x) and x in challenges]
    return (str(policy.get("run_id") or DEFAULT_RUN_ID), policy, challenges,
            allowed, challenge_sha, _load_frozen_verifier(control_root))


def _records_terminal_state(
    records_payload: dict[str, Any] | None,
    challenges: dict[str, Any],
) -> dict[str, bool]:
    """Return task terminality from complete explicit test-index coverage.

    ``pilot/records.json`` is a query-row file.  A row for a task is not
    sufficient evidence that the task finished: multi-query tasks receive one
    row per test input, and a failed/empty row can still be present.  The
    collector only uses this value as provenance on a source receipt, so it
    must not turn partial local sync into a terminal claim.
    """
    expected: dict[str, set[int]] = {}
    for task_id, task in challenges.items():
        if not isinstance(task, dict) or not isinstance(task.get("test"), list):
            continue
        expected[str(task_id)] = set(range(len(task["test"])))
    seen: dict[str, set[int]] = {task_id: set() for task_id in expected}
    if isinstance(records_payload, dict):
        rows = records_payload.get("records")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                task_id = str(row.get("task_id") or "")
                index = row.get("test_index")
                if (task_id in seen and isinstance(index, int)
                        and not isinstance(index, bool)
                        and index in expected[task_id]):
                    seen[task_id].add(index)
    return {
        task_id: bool(indices) and indices <= seen[task_id]
        for task_id, indices in expected.items()
    }


def run_once(
    *,
    control_root: Path,
    source_root: Path,
    remote_root: str,
    archive_root: Path,
    ssh_host: str,
    ssh_key: str,
    task_ids: list[str] | None = None,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    run_id, policy, challenges, allowed, challenge_sha, verifier_source = _load_inputs(
        control_root, task_ids)
    if max_tasks is not None:
        allowed = allowed[:max(0, max_tasks)]
    known = _known_hashes(archive_root)
    records_state: dict[str, bool] = {}
    records_pair = _read_json_stable(source_root / "pilot/records.json")
    if records_pair and isinstance(records_pair[0], dict):
        records_state = _records_terminal_state(records_pair[0], challenges)
    expected_query_counts = {
        task_id: len((challenges.get(task_id) or {}).get("test") or [])
        for task_id in allowed
    }
    candidates = _remote_scan(
        ssh_host, ssh_key, remote_root, allowed, known,
        expected_query_counts=expected_query_counts)
    results: list[dict[str, Any]] = []
    for item in candidates:
        try:
            results.append(_capture_candidate(
                item, run_id=run_id, archive_root=archive_root,
                challenges=challenges, verifier_source=verifier_source,
                records_state=records_state,
                remote_records_state=item.get("_remote_records_metadata")))
        except Exception as exc:
            results.append({"task_id": item.get("task_id"), "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"})
    source_state = "terminal" if (source_root / "TERMINAL").exists() else "running"
    _write_index(archive_root, run_id, results, source_state)
    return {
        "schema": "opencode-rlm-early-source-scan-result-v1",
        "run_id": run_id,
        "challenge_sha256": challenge_sha,
        "source_state": source_state,
        "tasks_scanned": len(allowed),
        "candidates_seen": len(candidates),
        "captured": sum(item.get("status") == "captured" for item in results),
        "training_passed": sum(item.get("training_status") == "passed" for item in results),
        "errors": [item for item in results if item.get("status") == "error"],
        "results": results,
        "archive_root": str(archive_root),
        "query_execution_performed": False,
        "query_labels_or_solutions_copied": False,
        "timing_claim_policy": (
            "early_source_candidate is source preservation only; preterminal generation "
            "is never proven. Remote records metadata is authoritative only for the "
            "same scan timestamp; missing metadata is unknown."),
    }


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-root", type=Path, default=DEFAULT_CONTROL_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    parser.add_argument("--task-id", action="append", dest="task_ids")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-seconds", type=float, default=15.0)
    return parser.parse_args()


def main() -> int:
    args = _args()
    while True:
        try:
            result = run_once(
                control_root=args.control_root, source_root=args.source_root,
                remote_root=args.remote_root, archive_root=args.archive_root,
                ssh_host=args.ssh_host, ssh_key=args.ssh_key,
                task_ids=args.task_ids, max_tasks=args.max_tasks,
            )
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        except Exception as exc:
            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                             indent=2, sort_keys=True), flush=True)
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        if (Path(args.source_root) / "TERMINAL").exists():
            return 0
        time.sleep(max(2.0, float(args.interval_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
