#!/usr/bin/env python3
"""Exercise the handoff runner through the real capture proxy and verifier."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time


VALID_SOURCE = "def transform(grid):\n    return [[1]]\n"


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(size)
        payload = {
            "id": "smoke",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": VALID_SOURCE},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 9, "total_tokens": 20},
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    fake_thread = threading.Thread(target=fake.serve_forever, daemon=True)
    fake_thread.start()
    proxy = None
    run_rc = None
    try:
        with tempfile.TemporaryDirectory(prefix="arc-handoff-smoke-") as temp_name:
            temp = Path(temp_name)
            cohort_path = temp / "cohort.json"
            cohort_path.write_text(
                json.dumps(
                    {
                        "schema": "opencode-reasoning-code-handoff-v1",
                        "items": [
                            {
                                "task_id": "smoke000",
                                "task": {
                                    "train": [{"input": [[0]], "output": [[1]]}],
                                    "test": [{"input": [[2]]}],
                                },
                                "view": "identity",
                                "source_sample_key": "smoke",
                                "source": "def transform(grid): return grid",
                                "feedback": "training mismatch",
                                "seed": 20260907,
                                "selected_by": "smoke",
                                "prior_arm": "repair_think4k",
                                "prior_content": "old visible draft",
                                "prior_reasoning": "old reasoning",
                                "prior_training_ok": False,
                            }
                        ],
                    }
                )
                + "\n"
            )
            capture_root = temp / "capture"
            results_root = temp / "results"
            proxy_port = free_port()
            proxy_log = temp / "proxy.log"
            proxy = subprocess.Popen(
                [
                    sys.executable,
                    str(args.runtime / "scripts" / "capture_openai_http_traffic.py"),
                    "--listen-host",
                    "127.0.0.1",
                    "--listen-port",
                    str(proxy_port),
                    "--upstream-host",
                    "127.0.0.1",
                    "--upstream-port",
                    str(fake.server_port),
                    "--capture-root",
                    str(capture_root),
                ],
                stdout=proxy_log.open("w"),
                stderr=subprocess.STDOUT,
            )
            for _ in range(60):
                if "capture_proxy_ready" in proxy_log.read_text():
                    break
                if proxy.poll() is not None:
                    raise RuntimeError("capture proxy exited before ready")
                time.sleep(0.1)
            else:
                raise RuntimeError("capture proxy did not become ready")
            started = time.time()
            command = [
                sys.executable,
                str(args.runner),
                "--runtime",
                str(args.runtime),
                "--cohort",
                str(cohort_path),
                "--root",
                str(results_root),
                "--base-url",
                f"http://127.0.0.1:{proxy_port}",
                "--model-id",
                "smoke-model",
                "--started-unix",
                str(started),
                "--budget",
                "120",
                "--concurrency",
                "14",
                "--bwrap-bin",
                "/usr/bin/bwrap",
            ]
            completed = subprocess.run(
                command,
                check=False,
                text=True,
                capture_output=True,
                timeout=90,
                env={**dict(__import__("os").environ), "PYTHONPATH": str(args.runtime)},
            )
            run_rc = completed.returncode
            if run_rc != 0:
                raise RuntimeError(
                    "runner smoke failed: " + (completed.stdout + completed.stderr)[-4000:]
                )
            result_path = results_root / "code_handoff" / "smoke000" / "result.json"
            result = json.loads(result_path.read_text())
            if not result["training_ok"]:
                raise RuntimeError(f"training verifier failed: {result}")
            captured = sorted(
                path
                for path in capture_root.iterdir()
                if path.is_dir() and path.name[:6].isdigit()
            )
            if len(captured) != 1:
                raise RuntimeError(f"expected one captured request, found {len(captured)}")
            stage = result["stages"][0]
            model_result = stage["model_result"]
            payload = {
                "schema": "opencode-reasoning-code-handoff-cpu-smoke-v1",
                "runner_returncode": run_rc,
                "capture_request_count": len(captured),
                "capture_root_precreated": False,
                "results_root_precreated": False,
                "training_exact": result["training_ok_within_budget"],
                "max_tokens": model_result["max_tokens"],
                "thinking_token_budget": model_result["thinking_token_budget"],
                "enable_thinking": model_result["enable_thinking"],
                "query_inputs_executed": result["query_inputs_executed"],
                "query_outputs_available": result["query_outputs_available"],
                "sandbox_network_mode": "isolated",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            print(json.dumps(payload, sort_keys=True))
    finally:
        if proxy is not None and proxy.poll() is None:
            proxy.terminate()
            try:
                proxy.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait()
        fake.shutdown()
        fake.server_close()


if __name__ == "__main__":
    main()
