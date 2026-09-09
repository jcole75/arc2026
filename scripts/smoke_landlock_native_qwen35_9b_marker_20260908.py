#!/usr/bin/env python3
"""Run a label-free native OpenCode marker-write smoke against Qwen3.5-9B.

This exercises the actual OpenCode executable, the actual Qwen3.5-9B vLLM
endpoint, and the opt-in Landlock LocalModelRelay bridge.  The workspace has
no ARC data; success is defined only by one host-verified marker file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from src.modules.opencode_arc_runner import LocalModelRelay, run_opencode_agent


MODEL = "qwen35-9b-l4-tp2-context65536"
MARKER_NAME = "native_qwen35_landlock_marker.json"
MARKER_BYTES = b'{"marker":"native-qwen35-landlock","status":"ok"}\n'


def _workspace(root: Path, base_url: str) -> None:
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"llama.cpp/{MODEL}",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                "models": {
                    MODEL: {
                        "name": MODEL,
                        "limit": {"context": 65536, "output": 32768},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "bash": "deny",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
        },
    }
    (root / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (root / "rlm_config.json").write_text(
        json.dumps(
            {
                "base_url": base_url,
                "model_id": MODEL,
                "deadline_unix": time.time() + 1800,
                "seed": 20260909,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode-bin", required=True, type=Path)
    parser.add_argument("--bwrap-bin", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8041")
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    smoke_root = Path(tempfile.mkdtemp(prefix="native-qwen35-landlock-", dir=args.output_root))
    workspace = smoke_root / "workspace"
    workspace.mkdir()
    _workspace(workspace, args.base_url)
    marker = workspace / MARKER_NAME
    budget = smoke_root / "host-budget"
    prompt = (
        "Use the write tool to create a file named "
        f"{MARKER_NAME} in the current workspace. Its exact UTF-8 contents must be "
        '{"marker":"native-qwen35-landlock","status":"ok"} followed by a newline. '
        "After the write succeeds, stop. Do not use bash, web, or any other tool."
    )
    result: dict = {}
    content = ""
    trace: list[dict] = []
    original_opencode = (workspace / "opencode.json").read_bytes()
    original_rlm = (workspace / "rlm_config.json").read_bytes()
    try:
        with LocalModelRelay(
            args.base_url,
            rlm_budget_path=budget,
            rlm_deadline_unix=time.time() + 1800,
        ) as relay:
            if relay.socket_path is None:
                raise RuntimeError("LocalModelRelay did not expose a Unix socket")
            from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge

            with LandlockRLMRelayBridge(relay.socket_path) as bridge:
                result, content, trace = run_opencode_agent(
                    workspace,
                    base_url=args.base_url,
                    model=f"llama.cpp/{MODEL}",
                    timeout_s=1800,
                    opencode_bin=str(args.opencode_bin),
                    sandbox=True,
                    bwrap_bin=str(args.bwrap_bin),
                    prompt=prompt,
                    variant="xhigh",
                    sandbox_network_mode="landlock",
                    landlock_rlm_bridge=True,
                    rlm_budget_path=budget,
                    rlm_deadline_unix=time.time() + 1800,
                )
                result["bridge_port"] = bridge.port
    finally:
        audit = workspace / ".sandbox" / "landlock_config_audit.json"
        summary = {
            "schema": "opencode-qwen35-9b-native-landlock-marker-smoke-v1",
            "status": "passed" if result.get("returncode") == 0 and marker.is_file() else "failed",
            "model": MODEL,
            "arc_data_used": False,
            "query_labels_used": False,
            "native_opencode_returncode": result.get("returncode"),
            "landlock_rlm_bridge": result.get("landlock_rlm_bridge"),
            "events": result.get("events"),
            "usage": result.get("usage"),
            "trace_names": [str(row.get("name") or "") for row in trace],
            "marker_exists": marker.is_file(),
            "marker_sha256": _sha256(marker) if marker.is_file() else None,
            "marker_bytes": marker.stat().st_size if marker.is_file() else None,
            "marker_exact": marker.read_bytes() == MARKER_BYTES if marker.is_file() else False,
            "protected_config_audit": (
                json.loads(audit.read_text(encoding="utf-8")) if audit.is_file() else None
            ),
            "config_restored": (
                (workspace / "opencode.json").read_bytes() == original_opencode
                and (workspace / "rlm_config.json").read_bytes() == original_rlm
            ),
            "host_budget_count": budget.read_text(encoding="ascii") if budget.is_file() else "0",
            "content_characters": len(content),
            "smoke_root": str(smoke_root),
        }
        (smoke_root / "RESULT.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
