#!/usr/bin/env python3
"""Observe, archive, and safely finish the bounded Vast v25 L4x4 smoke.

This controller owns no model process.  It mirrors the small remote run root
while the runner is active, waits for the runner's terminal marker, verifies
the final (or failure) manifest locally, and only then invokes the existing
numeric-ID/label guard.  The status file is atomically replaced on every
meaningful observation so the dashboard never reads a partial JSON document.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from typing import Any


REPO = Path("/home/jcole75/arc2026")
STATUS = REPO / "eval_out/opencode_v25_vast_l4x4_smoke_20260907/LIVE_STATUS.json"
RECEIPT = REPO / "eval_out/opencode_v25_vast_l4x4_smoke_20260907/CONTROLLER_RECEIPT.json"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/opencode-v25-vast-l4x4-smoke-20260907")
INSTANCE_ID = 50166171
EXPECTED_LABEL = "arc-opencode-v25-l4x4-smoke-20260907"
REMOTE_HOST = "root@ssh1.vast.ai"
REMOTE_PORT = 16170
REMOTE_KEY = Path("/home/jcole75/.ssh/vast_ai_ed25519")
REMOTE_BASE = "/workspace/opencode-v25-vast-l4x4-smoke-20260907"
REMOTE_ENV_FILE = REPO / ".env"
GUARD = REPO / "scripts/vast_instance_guard.py"
HARD_LIMIT_TIMER = "arc-vast-opencode-v25-l4x4-hard-limit-20260907.timer"
EVIDENCE_MANIFEST = "ARCHIVE_EVIDENCE_SHA256SUMS"
# A completed run is normally eligible for exact-ID/label destruction after
# its archive is verified.  Debug/review runs can opt out explicitly while
# retaining the independent absolute hard-limit timer as the safety owner.
KEEP_INSTANCE = False
# These are reproducible dependency/runtime caches.  The workspace itself,
# including .sandbox event logs, prompts, solver.py, and tool traces, remains
# in the archive.  The patterns are also passed to rsync so a duplicate cache
# is not copied before the local recursive manifest is made.
SYNC_CACHE_EXCLUDES = ("*.part", ".cache/", "node_modules/", "__pycache__/")
EVIDENCE_CACHE_DIRS = frozenset({".cache", "node_modules", "__pycache__"})


def now() -> float:
    return time.time()


def iso(value: float | None = None) -> str:
    return datetime.fromtimestamp(value if value is not None else now(), timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_status() -> dict[str, Any]:
    try:
        payload = json.loads(STATUS.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_status(**updates: Any) -> dict[str, Any]:
    payload = load_status()
    payload.update(updates)
    # A prepared dashboard status may say ``pending`` until the observer gets
    # its first live probe.  Once this controller owns the remote root, clear
    # those stale fields so the UI cannot render an active rental as queued.
    observed_state = str(updates.get("state") or "")
    if observed_state in {"controller_starting", "running", "terminal_observed", "observing"}:
        payload.update({"active": True, "final": False, "actual_status": "running", "error": ""})
    elif observed_state in {"archived_waiting_hard_limit", "archived_waiting_keep_instance"}:
        verification = payload.get("archive_verification") or {}
        terminal_rc = str(verification.get("terminal_rc") or "")
        failed = verification.get("classification") != "final_manifest" or terminal_rc != "0"
        payload.update({
            "active": False,
            "final": True,
            "actual_status": "failed" if failed else "complete",
            "error": (
                f"Runner exited with rc {terminal_rc}; no task results were published."
                if failed else ""
            ),
        })
    payload.update({
        "schema": "vast-opencode-v25-l4x4-lifecycle-v1",
        "id": INSTANCE_ID,
        "label": EXPECTED_LABEL,
        "observed_unix": now(),
        "observed_utc": iso(),
        "controller": "vast_opencode_v25_l4x4_lifecycle_controller_20260907",
        "archive_root": str(ARCHIVE),
        "remote_base": REMOTE_BASE,
        "fallback_timer_preserved": True,
    })
    atomic_json(STATUS, payload)
    return payload


def command(
    args: list[str], timeout: float, cwd: Path | None = None,
    input_text: str | None = None,
) -> tuple[int, str, bool]:
    try:
        result = subprocess.run(
            args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False, cwd=str(cwd) if cwd is not None else None,
            input=input_text,
        )
        return result.returncode, result.stdout[-4000:], False
    except subprocess.TimeoutExpired as exc:
        text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return 124, text[-4000:], True


def ssh_args() -> list[str]:
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2", "-o", "IdentitiesOnly=yes",
        "-i", str(REMOTE_KEY), "-p", str(REMOTE_PORT), REMOTE_HOST,
    ]


def ssh(script: str, timeout: float = 30.0) -> tuple[int, str, bool]:
    # Pass the script on stdin.  Vast's SSH front end prepends a banner and
    # concatenates positional remote-command arguments; bash -lc as separate
    # argv entries therefore loses the script after its first word.
    return command(ssh_args() + ["bash", "-s"], timeout, input_text=script)


def remote_run_root() -> tuple[str | None, dict[str, Any]]:
    script = (
        "base=" + shlex.quote(REMOTE_BASE) + "; "
        "if test -f \"$base/ASSET_SETUP_COMPLETE\" && test -d \"$base/run\"; "
        "then printf 'REMOTE_ROOT:%s\\n' \"$base/run\"; "
        "else printf 'REMOTE_ROOT:%s\\n' \"$base\"; fi"
    )
    rc, output, timed_out = ssh(script)
    root = None
    if rc == 0:
        for line in output.splitlines():
            if line.startswith("REMOTE_ROOT:"):
                root = line.split(":", 1)[1].strip()
                break
    return root, {"returncode": rc, "timed_out": timed_out, "output": output[-1000:]}


def provider_guard(dry_run: bool) -> tuple[int, str, bool]:
    args = [
        "/usr/bin/python3", str(GUARD), "--instance-id", str(INSTANCE_ID),
        "--expected-label", EXPECTED_LABEL, "--env-file", str(REMOTE_ENV_FILE),
    ]
    if dry_run:
        args.append("--dry-run")
    return command(args, 40)


def remote_terminal(root: str) -> dict[str, Any]:
    qroot = shlex.quote(root)
    script = f"""
set -u
root={qroot}
if test -s "$root/TERMINAL.rc"; then
  printf 'terminal_rc=%s\\n' "$(cat "$root/TERMINAL.rc")"
  test -f "$root/SHA256SUMS" && printf 'final_manifest=1\\n' || true
  test -f "$root/PARTIAL_SHA256SUMS" && printf 'partial_manifest=1\\n' || true
  test -f "$root/runner.rc" && printf 'runner_rc=%s\\n' "$(cat "$root/runner.rc")" || true
  test -f "$root/submission.json" && printf 'submission=1\\n' || true
  test -f "$root/records.json" && printf 'records=1\\n' || true
  exit 0
fi
exit 7
"""
    rc, output, timed_out = ssh(script)
    fields: dict[str, Any] = {
        "returncode": rc, "timed_out": timed_out,
        "terminal": False, "output": output[-1000:],
    }
    if rc != 0:
        return fields
    for line in output.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in {"final_manifest", "partial_manifest", "submission", "records"}:
            fields[key] = value == "1"
        elif key in {"terminal_rc", "runner_rc"}:
            try:
                fields[key] = int(value.strip())
            except ValueError:
                fields[key] = value.strip()
    fields["terminal"] = "terminal_rc" in fields
    return fields


def rsync_shell() -> str:
    return shlex.join([
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=12", "-o", "IdentitiesOnly=yes",
        "-i", str(REMOTE_KEY), "-p", str(REMOTE_PORT),
    ])


def sync_run(root: str, final: bool = False) -> dict[str, Any]:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    # Bundles normally expose BASE/run.  The fallback v25 launcher can use the
    # configured base itself as the run root when setup exits before creating
    # ASSET_SETUP_COMPLETE; a terminal direct root is still final evidence and
    # must be archived at the root, not demoted to bootstrap/.
    destination = ARCHIVE if root.endswith("/run") or (final and root == REMOTE_BASE) else ARCHIVE / "bootstrap"
    destination.mkdir(parents=True, exist_ok=True)
    args = [
        "timeout", "300" if final else "45", "rsync", "-a", "--partial",
        "--timeout=30",
    ]
    for pattern in SYNC_CACHE_EXCLUDES:
        args.append(f"--exclude={pattern}")
    args.extend(["-e", rsync_shell(), f"{REMOTE_HOST}:{root}/", f"{destination}/"])
    started = now()
    rc, output, timed_out = command(args, 320 if final else 65)
    return {
        "returncode": rc, "timed_out": timed_out,
        "elapsed_seconds": now() - started, "target": str(destination),
        "output": output[-1000:], "final": final,
        "excluded_paths": list(SYNC_CACHE_EXCLUDES),
    }


def _evidence_exclusion(relative: Path) -> str | None:
    """Return the exclusion reason for one archive-relative path."""
    if relative.parts and relative.parts[0] == "bootstrap":
        return "bootstrap/"
    if relative.name.endswith(".part"):
        return "*.part"
    for component in relative.parts:
        if component in EVIDENCE_CACHE_DIRS:
            return f"**/{component}/"
    return None


def _iter_evidence_files(root: Path):
    """Yield final-run files without traversing known disposable caches."""
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == EVIDENCE_MANIFEST:
            continue
        relative = path.relative_to(root)
        if _evidence_exclusion(relative) is not None:
            continue
        yield path, relative


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_evidence_manifest(root: Path) -> dict[str, Any]:
    """Write a recursive manifest for the final-run evidence tree.

    The runner's own manifest is intentionally retained and checked first,
    but it only covers its top-level files.  This second local manifest covers
    nested scratch workspaces and their prompts, event traces, code, and
    records.  Bootstrap and known dependency caches are reported as explicit
    exclusions rather than silently being mistaken for evidence.
    """
    lines: list[str] = []
    file_count = 0
    byte_count = 0
    exclusions: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == EVIDENCE_MANIFEST:
            continue
        relative = path.relative_to(root)
        reason = _evidence_exclusion(relative)
        if reason is not None:
            exclusions.add(reason)
            continue
        lines.append(f"{_sha256_file(path)}  {relative.as_posix()}\n")
        file_count += 1
        byte_count += path.stat().st_size
    manifest = root / EVIDENCE_MANIFEST
    temporary = root / f".{EVIDENCE_MANIFEST}.tmp"
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(manifest)
    return {
        "manifest": EVIDENCE_MANIFEST,
        "files": file_count,
        "bytes": byte_count,
        "excluded_paths": sorted(exclusions),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }


def verify_archive(remote_root: str, terminal: dict[str, Any]) -> dict[str, Any]:
    # Terminal runs use REMOTE_BASE/run and therefore archive directly at the
    # configured root.  Bootstrap files are deliberately kept in a subfolder.
    expected_remote_roots = {f"{REMOTE_BASE}/run", REMOTE_BASE}
    if remote_root not in expected_remote_roots:
        return {
            "verified": False,
            "reason": "terminal root is not the configured runner root",
            "remote_root": remote_root,
            "expected_remote_roots": sorted(expected_remote_roots),
        }
    required = [ARCHIVE / "TERMINAL.rc"]
    if not all(path.is_file() for path in required):
        return {"verified": False, "reason": "local terminal marker is absent"}
    local_rc = ARCHIVE.joinpath("TERMINAL.rc").read_text(encoding="utf-8").strip()
    remote_rc = str(terminal.get("terminal_rc", "")).strip()
    if local_rc != remote_rc:
        return {"verified": False, "reason": "terminal rc mismatch", "local_rc": local_rc, "remote_rc": remote_rc}
    remote_runner_rc = terminal.get("runner_rc")
    if remote_runner_rc is not None and str(remote_runner_rc).strip() != local_rc:
        return {
            "verified": False,
            "reason": "runner rc mismatch",
            "local_rc": local_rc,
            "remote_runner_rc": remote_runner_rc,
        }
    manifest = ARCHIVE / "SHA256SUMS"
    manifest_kind = "SHA256SUMS"
    if not manifest.is_file():
        manifest = ARCHIVE / "PARTIAL_SHA256SUMS"
        manifest_kind = "PARTIAL_SHA256SUMS"
    if not manifest.is_file():
        return {"verified": False, "reason": "no final or partial manifest"}
    # The runner writes a complete SHA256SUMS after normal finalization even
    # when the bounded solver returns a nonzero rc.  Only startup/early-exit
    # paths produce PARTIAL_SHA256SUMS, so classify from the artifact that is
    # actually present rather than assuming every nonzero rc is partial.
    remote_final_manifest = terminal.get("final_manifest")
    remote_partial_manifest = terminal.get("partial_manifest")
    if manifest_kind == "SHA256SUMS" and remote_final_manifest is False:
        return {
            "verified": False,
            "reason": "local final manifest absent on remote terminal receipt",
        }
    if manifest_kind == "PARTIAL_SHA256SUMS" and remote_partial_manifest is False:
        return {
            "verified": False,
            "reason": "local partial manifest absent on remote terminal receipt",
        }
    if local_rc == "0" and manifest_kind != "SHA256SUMS":
        return {
            "verified": False,
            "reason": "manifest kind does not match terminal rc",
            "manifest": manifest_kind,
            "expected": "SHA256SUMS",
        }
    rc, output, timed_out = command(["sha256sum", "-c", "--quiet", manifest.name], 180, cwd=ARCHIVE)
    if rc != 0 or timed_out:
        return {"verified": False, "reason": "manifest verification failed", "manifest": manifest_kind, "returncode": rc, "timed_out": timed_out, "output": output[-1000:]}
    evidence = write_evidence_manifest(ARCHIVE)
    evidence_rc, evidence_output, evidence_timed_out = command(
        ["sha256sum", "-c", "--quiet", EVIDENCE_MANIFEST],
        300,
        cwd=ARCHIVE,
    )
    if evidence_rc != 0 or evidence_timed_out:
        return {
            "verified": False,
            "reason": "recursive evidence manifest verification failed",
            "manifest": EVIDENCE_MANIFEST,
            "returncode": evidence_rc,
            "timed_out": evidence_timed_out,
            "output": evidence_output[-1000:],
        }
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    classification = (
        "final_manifest"
        if manifest_kind == "SHA256SUMS" and local_rc == "0"
        else "final_manifest_runner_error"
        if manifest_kind == "SHA256SUMS"
        else "partial_manifest"
    )
    return {
        "verified": True, "manifest": manifest_kind,
        "manifest_sha256": digest, "terminal_rc": local_rc,
        "classification": classification,
        "archive_path": str(ARCHIVE),
        "recursive_evidence": evidence,
    }


def fallback_deadline() -> float | None:
    rc, output, _ = command([
        "systemctl", "--user", "show", HARD_LIMIT_TIMER,
        "-p", "NextElapseUSecRealtimeUSec", "--value",
    ], 10)
    if rc != 0:
        return None
    try:
        micros = int(output.strip())
        return micros / 1_000_000.0 if micros else None
    except ValueError:
        # The fallback is a transient OnActiveSec timer, so systemd exposes
        # its next firing through list-timers rather than realtime usec.
        rc, listing, _ = command([
            "systemctl", "--user", "list-timers", HARD_LIMIT_TIMER,
            "--all", "--no-legend", "--no-pager",
        ], 10)
        if rc != 0:
            return None
        match = re.search(
            r"(?:^|\n)\S+\s+(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})\s+[A-Z]{2,5}\s+",
            listing,
        )
        if not match:
            return None
        try:
            local_zone = datetime.now().astimezone().tzinfo
            value = datetime.strptime(
                f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H:%M:%S",
            ).replace(tzinfo=local_zone)
            return value.timestamp()
        except ValueError:
            return None


def destroy_allowed(verification: dict[str, Any]) -> bool:
    """Allow provider destruction only for a verified successful run."""
    return bool(
        verification.get("verified")
        and verification.get("classification") == "final_manifest"
        and str(verification.get("terminal_rc")) == "0"
    )


def configure_from_args(args: argparse.Namespace) -> None:
    """Apply per-rental paths and identity without changing source defaults."""
    global ARCHIVE, EXPECTED_LABEL, INSTANCE_ID, RECEIPT, REMOTE_BASE
    global REMOTE_HOST, REMOTE_KEY, REMOTE_PORT, STATUS, HARD_LIMIT_TIMER, GUARD, KEEP_INSTANCE

    INSTANCE_ID = int(args.instance_id)
    EXPECTED_LABEL = str(args.expected_label)
    REMOTE_HOST = str(args.remote_host)
    REMOTE_PORT = int(args.remote_port)
    REMOTE_KEY = Path(args.remote_key).expanduser()
    REMOTE_BASE = str(args.remote_base)
    ARCHIVE = Path(args.archive).expanduser()
    STATUS = Path(args.status).expanduser()
    RECEIPT = Path(args.receipt).expanduser()
    GUARD = Path(args.guard).expanduser()
    HARD_LIMIT_TIMER = str(args.hard_limit_timer)
    KEEP_INSTANCE = bool(getattr(args, "keep_instance", False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--instance-id", type=int, default=INSTANCE_ID)
    parser.add_argument("--expected-label", default=EXPECTED_LABEL)
    parser.add_argument("--remote-host", default=REMOTE_HOST)
    parser.add_argument("--remote-port", type=int, default=REMOTE_PORT)
    parser.add_argument("--remote-key", type=Path, default=REMOTE_KEY)
    parser.add_argument("--remote-base", default=REMOTE_BASE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--status", type=Path, default=STATUS)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--guard", type=Path, default=GUARD)
    parser.add_argument("--hard-limit-timer", default=HARD_LIMIT_TIMER)
    parser.add_argument(
        "--keep-instance", action="store_true",
        help="preserve the rental after a verified terminal archive; the absolute hard-limit timer remains active",
    )
    args = parser.parse_args()
    configure_from_args(args)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    started = now()
    atomic_json(RECEIPT, {
        "schema": "vast-opencode-v25-l4x4-controller-receipt-v1",
        "started_utc": iso(started), "started_unix": started,
        "instance_id": INSTANCE_ID, "label": EXPECTED_LABEL,
        "remote_host": REMOTE_HOST, "remote_port": REMOTE_PORT,
        "remote_base": REMOTE_BASE, "archive_root": str(ARCHIVE),
        "remote_key_path": str(REMOTE_KEY), "controller_status_path": str(STATUS),
        "active_sync_exclusions": list(SYNC_CACHE_EXCLUDES),
        "recursive_evidence_manifest": EVIDENCE_MANIFEST,
        "terminal_markers": ["TERMINAL.rc", "SHA256SUMS", "PARTIAL_SHA256SUMS"],
        "destroy_guard": str(GUARD), "fallback_timer": HARD_LIMIT_TIMER,
        "keep_instance": KEEP_INSTANCE,
    })
    write_status(state="controller_starting", lifecycle="observing", start_utc=iso(started))
    last_guard = 0.0
    last_root: str | None = None
    while True:
        cycle_started = now()
        deadline = fallback_deadline()
        if deadline is not None:
            write_status(fallback_deadline_unix=deadline, fallback_deadline_utc=iso(deadline))

        if now() - last_guard >= 60:
            guard_rc, guard_output, guard_timeout = provider_guard(dry_run=True)
            last_guard = now()
            if guard_rc != 0:
                write_status(state="guard_error", lifecycle="observing", guard_returncode=guard_rc, guard_timed_out=guard_timeout, guard_output=guard_output)
            elif "already_absent" in guard_output:
                write_status(state="provider_absent", lifecycle="complete", provider_absent=True, guard_output=guard_output)
                return 0
            else:
                write_status(provider_guard="matched", provider_guard_output=guard_output)

        root, root_probe = remote_run_root()
        if root is None:
            write_status(state="ssh_or_root_unavailable", lifecycle="observing", remote_probe=root_probe)
            time.sleep(max(5.0, args.interval))
            continue
        last_root = root
        sync = sync_run(root)
        terminal = remote_terminal(root)
        updates: dict[str, Any] = {
            "remote_root": root, "remote_probe": root_probe,
            "last_sync": sync, "remote_terminal": terminal,
            "lifecycle": "terminal_observed" if terminal.get("terminal") else "observing",
            "state": "terminal_observed" if terminal.get("terminal") else "running",
            "cycle_elapsed_seconds": now() - cycle_started,
        }
        write_status(**updates)

        if terminal.get("terminal"):
            final_sync = sync_run(root, final=True)
            write_status(state="archiving", lifecycle="archiving", final_sync=final_sync)
            if final_sync.get("returncode") != 0 or final_sync.get("timed_out"):
                verification = {
                    "verified": False,
                    "reason": "final sync failed",
                    "final_sync": final_sync,
                }
            else:
                verification = verify_archive(root, terminal)
            write_status(archive_verification=verification)
            # A complete zero-exit run is safe to destroy after its final
            # manifest is verified.  A timeout, setup failure, or partial
            # archive remains available for diagnosis and correction until the
            # separate hard-limit timer takes ownership.
            if destroy_allowed(verification) and KEEP_INSTANCE:
                write_status(
                    state="archived_waiting_keep_instance",
                    lifecycle="archived_waiting_keep_instance",
                    destroyed=False,
                    destroy_deferred=True,
                    destroy_deferred_reason=(
                        "--keep-instance requested; verified archive is complete and "
                        "the independent absolute hard-limit timer remains active"
                    ),
                )
                return 0
            if destroy_allowed(verification):
                dry_rc, dry_output, dry_timeout = provider_guard(dry_run=True)
                write_status(destroy_preflight={"returncode": dry_rc, "timed_out": dry_timeout, "output": dry_output})
                if dry_rc == 0 and "already_absent" not in dry_output:
                    destroy_rc, destroy_output, destroy_timeout = provider_guard(dry_run=False)
                    if destroy_rc == 0:
                        write_status(state="destroyed", lifecycle="complete", destroyed=True, destroy_result={"returncode": destroy_rc, "timed_out": destroy_timeout, "output": destroy_output})
                        return 0
                    write_status(state="destroy_refused_or_failed", lifecycle="archived_waiting_destroy", destroy_result={"returncode": destroy_rc, "timed_out": destroy_timeout, "output": destroy_output})
            elif verification.get("verified"):
                write_status(
                    state="archived_waiting_hard_limit",
                    lifecycle="archived_waiting_hard_limit",
                    destroy_deferred=True,
                    destroy_deferred_reason="only successful zero-exit final manifests are auto-destroyed",
                )
            else:
                write_status(state="archive_pending", lifecycle="terminal_observed")

        # Do not attempt an early destruction on a deadline.  The pre-existing
        # exact-ID/label timer remains the emergency owner if this controller
        # or the remote runner fails; the status file records that ownership.
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
