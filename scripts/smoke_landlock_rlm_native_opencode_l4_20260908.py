#!/usr/bin/env python3
"""CPU-only native OpenCode + REPL bridge canary for a Vast L4 host.

The upstream is a local fake OpenAI-compatible server.  This proves process
and policy plumbing without invoking a model or reading ARC labels.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge  # noqa: E402
from src.modules.opencode_arc_runner import (  # noqa: E402
    LocalModelRelay,
    build_landlock_sandbox_command,
    run_opencode_agent,
    _temporary_landlock_relay_configs,
)


class FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:
        self.server.paths.append(self.path)  # type: ignore[attr-defined]
        body = b'{"object":"list","data":[]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.server.requests.append(json.loads(self.rfile.read(length)))  # type: ignore[attr-defined]
        self.server.paths.append(self.path)  # type: ignore[attr-defined]
        body = (
            b'data: {"choices":[{"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":2,"completion_tokens":2,"total_tokens":4}}\n\n'
            b"data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeUpstream)
        self.paths: list[str] = []
        self.requests: list[dict] = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    def __enter__(self) -> FakeServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _native_workspace(path: Path, base_url: str) -> tuple[bytes, bytes]:
    opencode = {
        "$schema": "https://opencode.ai/config.json",
        "model": "llama.cpp/fake",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": base_url + "/v1"},
                "models": {"fake": {"name": "fake", "limit": {"context": 8192, "output": 1024}}},
            }
        },
        "permission": {"*": "allow", "external_directory": "deny", "webfetch": "deny", "websearch": "deny"},
    }
    rlm = {"base_url": base_url, "model_id": "fake", "deadline_unix": time.time() + 120, "seed": 73}
    opencode_bytes = (json.dumps(opencode, indent=2) + "\n").encode()
    rlm_bytes = (json.dumps(rlm, indent=2) + "\n").encode()
    (path / "opencode.json").write_bytes(opencode_bytes)
    (path / "rlm_config.json").write_bytes(rlm_bytes)
    (path / "arc_data.json").write_text(json.dumps({"train": [{"input": [[1]], "output": [[1]]}]}))
    return opencode_bytes, rlm_bytes


def _run_repl_helper(workspace: Path, bridge: LandlockRLMRelayBridge, budget: Path, upstream_port: int) -> dict:
    cell = 'import json\nresult = llm_query("describe", train[0]["input"])\nprint(json.dumps(result))'
    code = (
        "from arc_training_repl import client; from pathlib import Path; import json; "
        f'print(json.dumps(client(Path.cwd(), {cell!r})))'
    )
    command = build_landlock_sandbox_command(
        scratch_dir=workspace,
        command=["/usr/bin/python3", "-c", code],
        allow_connect_ports=(bridge.port,),
    )
    result = subprocess.run(command, capture_output=True, text=True, timeout=40, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"REPL canary failed: {result.stderr[-2000:]}")
    reply = json.loads(result.stdout)
    if reply.get("error") is not None:
        raise RuntimeError(f"REPL helper returned an error: {reply}")
    helper_reply = json.loads(reply['stdout'])
    if helper_reply.get('error') is not None or helper_reply.get('content') != 'ok':
        raise RuntimeError(f'Helper failed to deliver the actual upstream answer: {helper_reply}')
    if helper_reply.get('finish_reason') != 'stop' or budget.read_text().strip() != '1':
        raise RuntimeError('Helper did not finish or consume the host-owned budget')
    # Verify the child could use the bridge but not its host-only budget file or
    # the fake upstream port.  The child reports only policy outcomes.
    direct_code = f"""
from pathlib import Path
import json
import socket

p = Path({str(budget)!r})
r = {{}}
try:
    p.read_text()
    r['budget_read'] = 'allowed'
except OSError:
    r['budget_read'] = 'denied'
s = socket.socket()
try:
    s.connect(('127.0.0.1', {upstream_port}))
    r['direct_upstream'] = 'allowed'
except OSError:
    r['direct_upstream'] = 'denied'
finally:
    s.close()
print(json.dumps(r))
"""
    direct = subprocess.run(
        build_landlock_sandbox_command(
            scratch_dir=workspace,
            command=["/usr/bin/python3", "-c", direct_code],
            allow_connect_ports=(bridge.port,),
        ),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if direct.returncode != 0:
        raise RuntimeError(f"policy probe failed: {direct.stderr[-2000:]}")
    return {"helper_reply": reply, "policy": json.loads(direct.stdout)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode-bin", required=True)
    parser.add_argument("--bwrap-bin", required=True)
    args = parser.parse_args()
    # Exercise the same host seed override used by the frozen pilot controller.
    os.environ['ARC_OPENCODE_SAMPLING_SEED'] = '73'
    temp_root = Path(tempfile.mkdtemp(prefix="arc-landlock-native-"))
    passed = False
    try:
        with FakeServer() as server:
            workspace = temp_root / "workspace"
            workspace.mkdir()
            base_url = f"http://127.0.0.1:{server.server_address[1]}"
            opencode_bytes, rlm_bytes = _native_workspace(workspace, base_url)
            (workspace / "arc_training_repl.py").write_text((ROOT / "scripts/arc_training_repl.py").read_text())
            (workspace / "arc_rlm_support.py").write_text((ROOT / "scripts/arc_rlm_support.py").read_text())
            budget = workspace.parent / "host-budget"
            with LocalModelRelay(base_url, rlm_budget_path=budget, rlm_deadline_unix=time.time() + 120) as model_relay:
                assert model_relay.socket_path is not None
                with LandlockRLMRelayBridge(model_relay.socket_path) as bridge:
                    result, _content, _trace = run_opencode_agent(
                        workspace,
                        base_url=base_url,
                        model="llama.cpp/fake",
                        timeout_s=45,
                        opencode_bin=args.opencode_bin,
                        sandbox=True,
                        bwrap_bin=args.bwrap_bin,
                        prompt="Reply with one short word and stop.",
                        sandbox_network_mode="landlock",
                        landlock_rlm_bridge=True,
                        rlm_budget_path=budget,
                        rlm_deadline_unix=time.time() + 120,
                    )
                    # The completed native call has restored its temporary URL.
                    # Keep the real helper inside its own live bridge config.
                    with _temporary_landlock_relay_configs(workspace, bridge.relay_url):
                        helper = _run_repl_helper(workspace, bridge, budget, server.server_address[1])
                    if helper["policy"] != {"budget_read": "denied", "direct_upstream": "denied"}:
                        raise RuntimeError(f"policy failure: {helper}")
            if (workspace / "opencode.json").read_bytes() != opencode_bytes:
                raise RuntimeError("opencode config was not restored")
            if (workspace / "rlm_config.json").read_bytes() != rlm_bytes:
                raise RuntimeError("RLM config was not restored")
            if len(server.requests) != 2 or server.requests[-1].get('seed') != 73:
                raise RuntimeError(f'Expected root and seeded helper requests: {[r.get("seed") for r in server.requests]}')
            passed = result.get("returncode") == 0
            print(
                json.dumps(
                    {
                        "status": "passed" if passed else "failed",
                        "native_opencode_returncode": result.get("returncode"),
                        "native_opencode_bridge": result.get("landlock_rlm_bridge"),
                        "repl_helper": "passed",
                        "policy": helper["policy"],
                        "gpu_requests": 0,
                        "upstream_paths": server.paths,
                        "host_budget_count": budget.read_text(encoding="ascii") if budget.exists() else "0",
                    },
                    sort_keys=True,
                )
            )
    finally:
        if passed:
            shutil.rmtree(temp_root, ignore_errors=True)
        else:
            print(json.dumps({"debug_workspace": str(temp_root)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
