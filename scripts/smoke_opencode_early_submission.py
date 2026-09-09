#!/usr/bin/env python3
"""Native OpenCode + stable watcher + sandbox worker + early publication smoke.

Uses a local fake model, synthetic training data, and no query solutions/GPU.
The fake model deliberately holds its final response until publication, proving
ordering without guessing from file mtimes or local record synchronization.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator
from scripts.opencode_early_answer_consumer import CheckpointConfig, consume_once
from scripts.opencode_early_snapshot_queue import create_task_sink
from scripts.probe_opencode_proot_native_tools import _final_text, _tool_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opencode-bin", required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    available, stop = threading.Event(), threading.Event()
    state = {"requests": [], "checkpoint": None, "errors": []}

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(payload)
            if len(state["requests"]) == 1:
                body = _tool_call("bash", "write-partial-solver", {
                    "command": "cat > solver.py <<'PY'\ndef transform(grid):\n    return [[1]]\nPY",
                    "description": "Write provisional training transform"})
            else:
                if not available.wait(35):
                    state["errors"].append("no checkpoint while native model continuation was waiting")
                body = _final_text("Synthetic run complete.")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    task = {"train": [{"input": [[0]], "output": [[1]]},
                      {"input": [[2]], "output": [[3]]}], "test": [{"input": [[8]]}]}
    challenges = root / "challenges.json"
    challenges.write_text(json.dumps({"abcdef12": task}))
    workspace = root / "workspace"
    evaluator.harness.seed_task_code_workspace(task, workspace, base_url=base_url,
        model_id="probe-model", include_test_inputs=False)
    (workspace / "tests.py").write_text(evaluator.TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(evaluator.ROOT)))
    evaluator.set_workspace_phase(workspace, bash_allowed=True, edit_allowed=True, read_allowed=True,
        context_size=16384, output_limit=4096, model_id="probe-model")
    fixture = evaluator.create_host_fixture(workspace)
    import hashlib
    digest = hashlib.sha256(challenges.read_bytes()).hexdigest()
    sink = create_task_sink(queue_root=root / "queue", task_id="abcdef12", task=task,
        challenge_path=challenges, challenge_sha256=digest, provenance_path=challenges,
        provenance_sha256=digest, run_id="native-early-smoke", scratch_root=workspace)
    checkpoint = CheckpointConfig(root / "checkpoints", challenges, "native-early-smoke", started)

    def observe():
        try:
            while not stop.is_set():
                result = consume_once(queue_root=root / "queue", output_root=root / "worker",
                    solver_workspaces=[workspace], checkpoint=checkpoint)
                receipt = result.get("checkpoint_receipt")
                if receipt and receipt["available_queries"]:
                    state["checkpoint"] = receipt
                    available.set()
                    return
                stop.wait(.1)
        except Exception as exc:
            state["errors"].append(repr(exc))
            available.set()

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    stage_args = SimpleNamespace(stage_timeout=50, atomic_commit_tool=False,
        raw_tool_recovery_rounds=0, max_agent_steps=0, max_unmodified_solver_steps=0,
        base_url=base_url, model_id="probe-model", opencode_bin=args.opencode_bin,
        opencode_sandbox=True, sandbox_network_mode="isolated", bwrap_bin="/usr/bin/bwrap",
        opencode_variant="xhigh", context_compaction_threshold_chars=0, context_compaction_tail_chars=0)
    try:
        result = evaluator.run_stage(workspace, name="solver",
            prompt="Infer one transform from the training pairs and write solver.py. Use training feedback.",
            session_id=None, stop_path=None, args=stage_args, host_fixture=fixture,
            stop_on_training_pass=False, source_snapshot_sink=sink)
        terminal = time.time()
    finally:
        stop.set()
        observer.join(timeout=20)
        server.shutdown()
        server.server_close()
    (root / "MODEL_REQUESTS.json").write_text(json.dumps(state["requests"], indent=2))
    (root / "STAGE_RESULT.json").write_text(json.dumps(result, indent=2, default=str))
    receipt = state["checkpoint"]
    report = {"status": "passed" if receipt and not state["errors"] else "failed",
              "errors": state["errors"], "native_model_requests": len(state["requests"]),
              "gpu_calls": 0, "query_solutions_loaded": False,
              "task_terminal_unix": terminal, "checkpoint": receipt,
              "prediction_available_before_terminal": bool(receipt and receipt["submission_durable_unix"] < terminal),
              "source_snapshot_count": len(result["model_result"].get("source_snapshot_journal", []))}
    (root / "SMOKE_RECEIPT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, sort_keys=True))
    if report["status"] != "passed" or not report["prediction_available_before_terminal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
