#!/usr/bin/env python3
"""Acknowledge a durable ARC prediction snapshot in a remote clock domain.

This is a model-free, label-free bridge for runs whose admission clock is kept
on another host.  It validates one immutable early-submission snapshot locally,
then performs one read-only SSH request that returns ``time.time()`` on the
declared remote host.  The receipt records a conservative *upper bound* for
when the already-durable snapshot was available in that remote clock domain.

The receipt deliberately does not estimate a clock offset and does not claim
that the remote timestamp is the snapshot publication time.  It also never
writes to the remote host, starts a model, reads query answers, or scores a
prediction.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from typing import Any


SCHEMA = "arc-early-snapshot-remote-clock-ack-v1"
COMPLETE_SCHEMA = "opencode-early-submission-complete-v1"
MANIFEST_SCHEMA = "opencode-early-submission-v1"
RECEIPT_SCHEMA = "opencode-early-submission-receipt-v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REMOTE_TIME_CODE = (
    "import json,time; "
    "print(json.dumps({'remote_unix':time.time()}, separators=(',', ':')))"
)
HOST_CLOCK_TOLERANCE_SECONDS = 0.05


class AcknowledgementError(RuntimeError):
    """The local snapshot or the read-only clock acknowledgement is invalid."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AcknowledgementError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise AcknowledgementError(f"{label} must be a finite number")
    return result


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise AcknowledgementError(f"{label} must be a lowercase SHA-256 hash")
    return value


def _regular_file(path: Path, label: str) -> Path:
    """Return an absolute regular file while rejecting symlinked paths."""
    path = Path(path)
    if not path.is_absolute():
        path = path.absolute()
    if path.is_symlink() or not path.is_file():
        raise AcknowledgementError(f"{label} must be an existing regular file: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise AcknowledgementError(f"{label} has a symlinked parent: {path}")
    return path


def _stable_bytes(path: Path, label: str) -> bytes:
    first = path.read_bytes()
    second = path.read_bytes()
    if first != second:
        raise AcknowledgementError(f"{label} changed while being read: {path}")
    return first


def _stable_json(path: Path, label: str) -> tuple[bytes, Any]:
    data = _stable_bytes(path, label)
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise AcknowledgementError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, Mapping):
        raise AcknowledgementError(f"{label} must contain a JSON object: {path}")
    return data, value


def _artifact(snapshot: Path, name: str) -> tuple[Path, bytes, Mapping[str, Any]]:
    path = _regular_file(snapshot / f"{name}.json", f"snapshot {name}")
    data, value = _stable_json(path, f"snapshot {name}")
    return path, data, value


def validate_snapshot(complete_path: Path) -> dict[str, Any]:
    """Validate one complete, hash-bound early prediction snapshot.

    Only the completion marker and its three hash-bound JSON artifacts are
    consumed.  No challenge solution or query answer is loaded.  The returned
    binding contains the content hashes needed to make the later acknowledgement
    auditable.
    """
    complete_path = _regular_file(Path(complete_path), "snapshot COMPLETE marker")
    snapshot = complete_path.parent
    if snapshot.name in {"", ".", ".."} or snapshot.parent.name != "snapshots":
        raise AcknowledgementError(
            "snapshot COMPLETE marker must be directly under a snapshots/<id> directory"
        )
    complete_bytes, complete = _stable_json(complete_path, "snapshot COMPLETE marker")
    if (complete.get("schema_version") != COMPLETE_SCHEMA
            or complete.get("status") != "complete"
            or complete.get("snapshot_id") != snapshot.name):
        raise AcknowledgementError("snapshot COMPLETE marker is not a complete early snapshot")

    submission_path, submission_bytes, submission = _artifact(snapshot, "submission")
    manifest_path, manifest_bytes, manifest = _artifact(snapshot, "manifest")
    receipt_path, receipt_bytes, receipt = _artifact(snapshot, "receipt")

    submission_sha = _sha(complete.get("submission_sha256"), "COMPLETE submission_sha256")
    manifest_sha = _sha(complete.get("manifest_sha256"), "COMPLETE manifest_sha256")
    receipt_sha = _sha(complete.get("receipt_sha256"), "COMPLETE receipt_sha256")
    if _sha256_bytes(submission_bytes) != submission_sha:
        raise AcknowledgementError("snapshot submission hash does not match COMPLETE")
    if _sha256_bytes(manifest_bytes) != manifest_sha:
        raise AcknowledgementError("snapshot manifest hash does not match COMPLETE")
    if _sha256_bytes(receipt_bytes) != receipt_sha:
        raise AcknowledgementError("snapshot receipt hash does not match COMPLETE")

    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise AcknowledgementError("snapshot manifest schema is unsupported")
    if manifest.get("submission_sha256") != submission_sha:
        raise AcknowledgementError("snapshot manifest submission hash is not tied to COMPLETE")
    if manifest.get("snapshot_id") is not None and manifest.get("snapshot_id") != snapshot.name:
        raise AcknowledgementError("snapshot manifest identity does not match COMPLETE")
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise AcknowledgementError("snapshot manifest has no run_id")
    if manifest.get("selection_uses_query_labels") is not False:
        raise AcknowledgementError("snapshot selection is not explicitly label-free")
    if not isinstance(submission, Mapping):  # _stable_json already checks this; keep contract visible.
        raise AcknowledgementError("snapshot submission is not an object")

    if (receipt.get("schema_version") != RECEIPT_SCHEMA
            or receipt.get("snapshot_id") != snapshot.name
            or receipt.get("run_id") != run_id):
        raise AcknowledgementError("snapshot receipt identity does not match manifest")
    if receipt.get("scoring_performed") is not False:
        raise AcknowledgementError("snapshot receipt does not prove that scoring was disabled")
    expected_submission = str(submission_path.resolve())
    expected_manifest = str(manifest_path.resolve())
    if (receipt.get("submission_path") != expected_submission
            or receipt.get("manifest_path") != expected_manifest):
        raise AcknowledgementError("snapshot receipt paths do not bind its artifacts")

    # The COMPLETE file itself is the input snapshot identity.  Its hash is
    # intentionally carried alongside all three artifact hashes; consumers can
    # verify either the marker or the complete content-addressed set.
    return {
        "snapshot_id": snapshot.name,
        "run_id": run_id,
        "snapshot_directory": str(snapshot.resolve()),
        "complete_path": str(complete_path.resolve()),
        "complete_sha256": _sha256_bytes(complete_bytes),
        "manifest_path": expected_manifest,
        "manifest_sha256": manifest_sha,
        "submission_path": expected_submission,
        "submission_sha256": submission_sha,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": receipt_sha,
        "query_labels_read_by_ack": False,
    }


def _validate_ssh_host(host: str) -> str:
    if not isinstance(host, str) or not host or host.startswith("-") or any(
        char.isspace() or char == "\x00" for char in host
    ):
        raise AcknowledgementError("SSH host must be a nonempty explicit host without whitespace")
    return host


def build_ssh_argv(host: str, key: Path) -> list[str]:
    """Build fixed SSH argv with a shell-quoted remote command.

    OpenSSH joins the arguments after the destination before handing them to
    the remote login shell.  Keeping the complete ``python3 -c`` invocation in
    one ``shlex.join`` result makes that remote-shell step deterministic while
    keeping all local subprocess construction free of a local shell.
    """
    host = _validate_ssh_host(host)
    key = _regular_file(Path(key), "SSH key")
    remote_command = shlex.join(["python3", "-c", REMOTE_TIME_CODE])
    return [
        "ssh", "-i", str(key),
        "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "ConnectTimeout=10",
        host, remote_command,
    ]


def _remote_timestamp(stdout: str) -> float:
    if not isinstance(stdout, str):
        raise AcknowledgementError("remote clock response must be text")
    try:
        value = json.loads(stdout.strip())
    except (ValueError, TypeError) as exc:
        raise AcknowledgementError("remote clock response is not valid JSON") from exc
    if not isinstance(value, Mapping) or set(value) != {"remote_unix"}:
        raise AcknowledgementError("remote clock response has an unexpected shape")
    result = _finite(value.get("remote_unix"), "remote_unix")
    if result < 0:
        raise AcknowledgementError("remote_unix must be non-negative")
    return result


def bound_remote_ack(
    *,
    host_sent_unix: float,
    host_received_unix: float,
    host_monotonic_sent: float,
    host_monotonic_received: float,
    remote_unix: float,
) -> dict[str, float | bool]:
    """Validate and describe one bounded host request/remote clock sample."""
    sent = _finite(host_sent_unix, "host_sent_unix")
    received = _finite(host_received_unix, "host_received_unix")
    mono_sent = _finite(host_monotonic_sent, "host_monotonic_sent")
    mono_received = _finite(host_monotonic_received, "host_monotonic_received")
    remote = _finite(remote_unix, "remote_unix")
    if sent < 0 or received < 0 or mono_sent < 0 or mono_received < 0 or remote < 0:
        raise AcknowledgementError("clock timestamps must be non-negative")
    wall_elapsed = received - sent
    mono_elapsed = mono_received - mono_sent
    if wall_elapsed < 0 or mono_elapsed < 0:
        raise AcknowledgementError("host clock moved backwards during remote acknowledgement")
    if abs(wall_elapsed - mono_elapsed) > HOST_CLOCK_TOLERANCE_SECONDS:
        raise AcknowledgementError("host wall and monotonic request bounds disagree")
    return {
        "host_sent_unix": sent,
        "host_received_unix": received,
        "host_monotonic_sent": mono_sent,
        "host_monotonic_received": mono_received,
        "round_trip_seconds": wall_elapsed,
        "monotonic_elapsed_seconds": mono_elapsed,
        "remote_ack_unix": remote,
        "remote_time_read_completed": True,
    }


def read_remote_clock(
    host: str,
    key: Path,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    wall_clock: Callable[[], float] = time.time,
    monotonic_clock: Callable[[], float] = time.monotonic,
    timeout_seconds: float = 20.0,
) -> dict[str, float | bool | str]:
    """Read remote ``time.time()`` once, retaining both host clock bounds."""
    if isinstance(timeout_seconds, bool) or not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0:
        raise AcknowledgementError("remote clock timeout must be positive")
    argv = build_ssh_argv(host, key)
    run = subprocess.run if runner is None else runner
    host_sent = wall_clock()
    mono_sent = monotonic_clock()
    try:
        completed = run(
            argv, capture_output=True, text=True, check=True,
            timeout=float(timeout_seconds),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcknowledgementError("remote clock SSH read failed") from exc
    host_received = wall_clock()
    mono_received = monotonic_clock()
    remote_unix = _remote_timestamp(completed.stdout)
    sample = bound_remote_ack(
        host_sent_unix=host_sent,
        host_received_unix=host_received,
        host_monotonic_sent=mono_sent,
        host_monotonic_received=mono_received,
        remote_unix=remote_unix,
    )
    sample.update({"ssh_host": _validate_ssh_host(host), "remote_writes": False})
    return sample


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _safe_output(path: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = path.absolute()
    if path.exists() or path.is_symlink():
        raise AcknowledgementError(f"refusing to overwrite acknowledgement: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise AcknowledgementError(f"acknowledgement output has a symlinked parent: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(parent.is_symlink() for parent in path.parents):
        raise AcknowledgementError(f"acknowledgement output has a symlinked parent: {path}")
    return path


def publish_no_clobber(path: Path, value: Mapping[str, Any]) -> Path:
    """Publish one fsynced JSON receipt without replacing an existing file."""
    path = _safe_output(Path(path))
    data = _json_bytes(value) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise AcknowledgementError(f"refusing to overwrite acknowledgement: {path}") from exc
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def acknowledge_snapshot(
    *, complete_path: Path, output_path: Path, host: str, key: Path,
    clock_reader: Callable[[str, Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate, remotely timestamp, revalidate, and publish one ACK receipt."""
    # Fail before opening the SSH connection when the requested destination is
    # already occupied.  publish_no_clobber repeats this check to close the
    # race between this preflight and the final hard-link publication.
    output_path = _safe_output(Path(output_path))
    before = validate_snapshot(complete_path)
    reader = read_remote_clock if clock_reader is None else clock_reader
    clock = dict(reader(host, key))
    after = validate_snapshot(complete_path)
    immutable_keys = (
        "snapshot_id", "complete_sha256", "manifest_sha256",
        "submission_sha256", "receipt_sha256",
    )
    if any(before[key_name] != after[key_name] for key_name in immutable_keys):
        raise AcknowledgementError("snapshot changed during remote clock acknowledgement")
    if not isinstance(clock.get("remote_ack_unix"), (int, float)) or isinstance(
        clock.get("remote_ack_unix"), bool
    ):
        raise AcknowledgementError("clock reader did not return remote_ack_unix")
    remote_ack = _finite(clock["remote_ack_unix"], "remote_ack_unix")
    if remote_ack < 0:
        raise AcknowledgementError("remote_ack_unix must be non-negative")
    if clock.get("remote_writes") is not False:
        raise AcknowledgementError("clock reader did not prove remote_writes is false")
    if clock.get("remote_time_read_completed") is not True:
        raise AcknowledgementError("clock reader did not prove a completed remote time read")
    receipt = {
        "schema_version": SCHEMA,
        "status": "complete",
        "input_snapshot": after,
        "remote_clock_sample": clock,
        "availability": {
            "snapshot_available_by_remote_unix": remote_ack,
            "bound": "upper_bound",
            "wallclock_offset_assumed": False,
            "exact_snapshot_publication_time": False,
            "interpretation": (
                "The validated local snapshot existed before the remote time "
                "query was sent; the returned remote timestamp is therefore a "
                "conservative availability upper bound in the remote clock "
                "domain, not an exact publication timestamp."
            ),
        },
        "query_labels_read": False,
        "model_requests": 0,
        "remote_writes": False,
    }
    receipt["ack_sha256"] = _sha256_bytes(_json_bytes(receipt))
    published = publish_no_clobber(output_path, receipt)
    result = dict(receipt)
    result["output_path"] = str(published.resolve())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", "--snapshot-complete", dest="complete", required=True,
                        type=Path, help="path to one snapshots/<id>/COMPLETE.json")
    parser.add_argument("--output", required=True, type=Path,
                        help="new local acknowledgement JSON path")
    parser.add_argument("--host", required=True,
                        help="explicit SSH host for the read-only remote clock query")
    parser.add_argument("--key", required=True, type=Path,
                        help="local SSH private key")
    args = parser.parse_args()
    try:
        result = acknowledge_snapshot(
            complete_path=args.complete, output_path=args.output,
            host=args.host, key=args.key,
        )
    except AcknowledgementError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
