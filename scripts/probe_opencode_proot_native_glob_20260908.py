#!/usr/bin/env python3
"""Exercise OpenCode's native ``glob`` tool inside the verified PRoot path.

This is a model-free fake-SSE canary.  It adds one native ``glob`` call to the
existing read/write/bash probe and records whether the returned listing
contains the workspace's ``solver.py``.  It never contacts a real model or
uses ARC inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import probe_opencode_proot_native_tools as probe  # noqa: E402


def _glob_do_post(self) -> None:  # noqa: ANN001
    length = int(self.headers.get("Content-Length", "0"))
    raw = self.rfile.read(length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        self.send_error(400, "invalid JSON")
        return
    self.state.requests.append({"headers": dict(self.headers), "payload": payload})
    with self.state.lock:
        number = len(self.state.requests)
    if self.state.native_tools_verified and number == 1:
        body = probe._tool_call("read", "probe-read", {"filePath": "/workspace/solver.py"})
    elif self.state.native_tools_verified and number == 2:
        body = probe._tool_call(
            "glob", "probe-glob", {"pattern": "*.py", "path": "/workspace"}
        )
    elif self.state.native_tools_verified and number == 3:
        body = probe._tool_call(
            "write", "probe-write",
            {"filePath": "/workspace/solver.py", "content": probe.EXPECTED_REPLACEMENT},
        )
    elif self.state.native_tools_verified and number == 4:
        body = probe._tool_call("bash", "probe-bash", {"command": "cat solver.py"})
    else:
        body = probe._final_text("probe complete")
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)


def _glob_validation(receipt: dict) -> dict:
    stdout = str(receipt["probe"].get("stdout_tail") or "")
    events = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    tool_events = [event for event in events if event.get("type") == "tool_use"]
    sequence = list(receipt["probe"].get("tool_sequence") or [])
    glob_outputs = [
        str(event.get("part", {}).get("state", {}).get("output", ""))
        for event in tool_events
        if event.get("part", {}).get("tool") == "glob"
    ]
    return {
        "tool_sequence": sequence,
        "glob_event_seen": "glob" in sequence,
        "glob_returned_solver_py": any("solver.py" in output for output in glob_outputs),
        "glob_output_sha256": [probe.hashlib.sha256(output.encode()).hexdigest() for output in glob_outputs],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode", type=Path, required=True)
    parser.add_argument("--proot", type=Path, required=True)
    parser.add_argument("--bwrap", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probe._FakeHandler.do_POST = _glob_do_post
    receipt = probe.run_probe(
        opencode=args.opencode.resolve(),
        proot=args.proot.resolve(),
        bwrap=args.bwrap.resolve() if args.bwrap and args.bwrap.is_file() else None,
        baseline_trace=None,
        native_tools_verified=True,
    )
    receipt["schema"] = "opencode_proot_native_glob_probe.v1"
    receipt["glob_validation"] = _glob_validation(receipt)
    validation = receipt["glob_validation"]
    receipt["glob_validation"]["pass"] = (
        validation["tool_sequence"][:4] == ["read", "glob", "write", "bash"]
        and validation["glob_returned_solver_py"]
        and receipt["probe"]["returncode"] == 0
        and receipt["probe"]["solver_after"] == probe.EXPECTED_REPLACEMENT
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"returncode": receipt["probe"]["returncode"], "glob_validation": receipt["glob_validation"]}))
    return 0 if receipt["glob_validation"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
