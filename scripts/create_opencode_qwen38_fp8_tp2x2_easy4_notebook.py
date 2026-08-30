#!/usr/bin/env python3
"""Build the four-task FP8 quality gate with two independent TP=2 replicas."""

from __future__ import annotations

import json
from pathlib import Path

import create_nvarc_opencode_ensemble_notebook as ensemble_builder
import create_opencode_qwen38_fp8_tp4_holdout15_notebook as tp4_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = (
    ROOT / "notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c4-easy4-fp8kv-kaggle.ipynb"
)

INTRO = """# ARC-2 strict easy4 — Qwen3.8-27B FP8, two TP=2 replicas

Private Kaggle L4x4 quality-and-throughput gate. Two independent official
Qwen3.8-27B FP8 vLLM replicas each span two L4s, use a 65K maximum context,
and admit three sequences. The four preregistered positive-control tasks are
distributed evenly across the replicas. MTP and prefix caching are disabled.

The KV cache is capped at 3.25 GiB per GPU.  The preceding 4.53 GiB automatic
cache left only 113--543 MiB free and both replicas died on 256--544 MiB
transient FP8 matmul allocations.  The smaller cache still holds roughly three
full 65K contexts, comfortably above the two live gate requests per replica.
Production may keep three shorter requests live per replica while vLLM queues
the remaining two global workers, reserving 1.28 GiB more headroom.  The
batched-token ceiling is also halved to bound large prefill temporaries.

vLLM's custom TP all-reduce is disabled.  On Kaggle's four-L4 topology its
CUDA IPC kernel failed during fixed-KV initialization with
``custom_all_reduce.cuh:455 invalid argument``.  TP=2 communication therefore
uses the standard NCCL path, trading a small collective overhead for a clean,
portable startup.

The task panel, strict prompt-only protocol, and xhigh reasoning envelope are
identical to the TP=4 easy4 gate. The notebook clock is extended to 100 minutes
after the TP=4 gate spent about ten minutes on startup and left only 51 minutes
for solving, producing no atomic task completion. This is a matched
topology/quality check, not an estimate of mean holdout performance.
"""


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one fragment, found {count}: {old}")
    return source.replace(old, new, 1)


SERVER_START = 'model_id = str(getattr(CFG, "ENSEMBLE_OPENCODE_MODEL_ID", "qwen38-27b-fp8"))'
SERVER_END = "sandbox_python_bin = Path(sys.executable).resolve()"

TP2X2_SERVER = r'''model_id = str(getattr(CFG, "ENSEMBLE_OPENCODE_MODEL_ID", "qwen38-27b-fp8"))
server_specs = (("0,1", 8085), ("2,3", 8086))
server_rows = []
for replica_index, (visible_devices, port) in enumerate(server_specs):
    server_log = working / f"vllm-fp8-tp2-replica{replica_index}-65k-c4-fp8kv.log"
    server_command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(model_root),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", model_id,
        "--tensor-parallel-size", "2",
        "--max-model-len", "65536",
        "--max-num-seqs", "3",
        "--max-num-batched-tokens", "8192",
        "--kv-cache-memory", "3489660928",
        "--kv-cache-dtype", "fp8_e4m3",
        "--disable-custom-all-reduce",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--language-model-only",
    ]
    server_env = os.environ.copy()
    server_env.update({
        "PYTHONPATH": str(vllm_target),
        "CUDA_VISIBLE_DEVICES": visible_devices,
        "HF_HOME": str(working / f"hf-cache-replica{replica_index}"),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "LIBRARY_PATH": ":".join(filter(None, (str(cuda_link_dir), server_env.get("LIBRARY_PATH", "")))),
        "LD_LIBRARY_PATH": ":".join(filter(None, (str(cuda_link_dir), server_env.get("LD_LIBRARY_PATH", "")))),
    })
    with server_log.open("w") as log_handle:
        process = subprocess.Popen(
            server_command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=server_env,
            start_new_session=True,
        )
    server_rows.append({
        "gpu": visible_devices,
        "pid": process.pid,
        "port": port,
        "log": str(server_log),
        "endpoint": f"http://127.0.0.1:{port}",
        "process": process,
        "command": server_command,
    })

deadline = time.time() + int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT", 1800))
ready_endpoints = set()
last_report = 0.0
while time.time() < deadline and len(ready_endpoints) != len(server_rows):
    for row in server_rows:
        process = row["process"]
        endpoint = row["endpoint"]
        if endpoint in ready_endpoints:
            continue
        if process.poll() is not None:
            tail = Path(row["log"]).read_text(errors="replace")[-16000:]
            raise RuntimeError(f"FP8 TP2 replica failed startup rc={process.poll()}:\n{tail}")
        try:
            with request.urlopen(endpoint + "/v1/models", timeout=5) as response:
                payload = json.loads(response.read())
            served = (payload.get("data") or [{}])[0]
            if response.status == 200 and int(served.get("max_model_len") or 0) == 65536:
                ready_endpoints.add(endpoint)
        except Exception:
            pass
    if len(ready_endpoints) == len(server_rows):
        break
    if time.time() - last_report >= 30:
        print(
            "Waiting for FP8 TP2x2 servers; ready=",
            len(ready_endpoints),
            "rc=",
            [row["process"].poll() for row in server_rows],
            flush=True,
        )
        last_report = time.time()
    time.sleep(5)
if len(ready_endpoints) != len(server_rows):
    tails = {
        row["endpoint"]: Path(row["log"]).read_text(errors="replace")[-8000:]
        for row in server_rows
    }
    raise RuntimeError(f"FP8 TP2x2 startup deadline exceeded: {tails}")

smoke_payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 1,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 0,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": True},
    "thinking_token_budget": 1,
    "reasoning_budget": 1,
    "reasoning_budget_tokens": 1,
    "reasoning_effort": "xhigh",
}
for row in server_rows:
    smoke_request = request.Request(
        row["endpoint"] + "/v1/chat/completions",
        data=json.dumps(smoke_payload).encode("utf-8"),
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(smoke_request, timeout=120) as response:
            smoke_response = json.loads(response.read())
        if response.status != 200 or not (smoke_response.get("choices") or []):
            raise RuntimeError(f"unexpected template smoke response: {smoke_response}")
    except Exception as exc:
        tail = Path(row["log"]).read_text(errors="replace")[-16000:]
        raise RuntimeError(f"FP8 TP2 xhigh template smoke failed: {exc}\n{tail}") from exc
print("Verified both FP8 TP2 xhigh request templates")

endpoints = [row["endpoint"] for row in server_rows]
'''


def build_notebook() -> dict:
    notebook = tp4_builder.build_notebook()
    notebook["cells"][0]["source"] = ensemble_builder._lines(INTRO)

    settings = ensemble_builder._text(notebook["cells"][1]["source"])
    settings = _replace_once(
        settings,
        "TOTAL_RUN_SECONDS = 72 * 60",
        "TOTAL_RUN_SECONDS = 100 * 60",
    )
    settings = _replace_once(
        settings,
        "FINAL_BUFFER_SECONDS = 10 * 60",
        "FINAL_BUFFER_SECONDS = 5 * 60",
    )
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_SERVER_COUNT = 1",
        "ENSEMBLE_OPENCODE_SERVER_COUNT = 2",
    )
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536",
        "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536",
    )
    # Public holdout prompts reach 4.7K tokens before OpenCode's own system and
    # tool history, and successful multi-turn traces grow much larger. A 65K
    # server preserves the evidence-backed 28K completion while reserving 37K
    # for the full prompt/history.  The explicit 3.25 GiB FP8 KV cache safely
    # holds three 65K slots per TP2 replica; the earlier 4.53 GiB automatic
    # cache left too little transient matmul headroom and both replicas OOMed.
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768",
        "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536",
    )
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768",
        "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 28672",
    )
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 30720",
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 28672",
    )
    notebook["cells"][1]["source"] = ensemble_builder._lines(settings)

    runtime = ensemble_builder._text(notebook["cells"][4]["source"])
    start = runtime.index(SERVER_START)
    end = runtime.index(SERVER_END, start)
    runtime = runtime[:start] + TP2X2_SERVER + "\n" + runtime[end:]
    runtime = _replace_once(
        runtime,
        '"server_command": server_command,',
        '"server_commands": [row["command"] for row in server_rows],',
    )
    runtime = _replace_once(runtime, '"endpoints": [endpoint],', '"endpoints": endpoints,')
    runtime = _replace_once(
        runtime,
        '"processes": [{"gpu": "0,1,2,3", "pid": process.pid, "port": port, "log": str(server_log)}],',
        '"processes": [{key: row[key] for key in ("gpu", "pid", "port", "log")} for row in server_rows],',
    )
    runtime = _replace_once(
        runtime,
        'print("Ready strict FP8 TP4 OpenCode server:", endpoint)',
        'print("Ready strict FP8 TP2x2 OpenCode servers:", endpoints)',
    )
    notebook["cells"][4]["source"] = ensemble_builder._lines(runtime)
    return notebook


def main() -> int:
    for path in ensemble_builder.EMBEDDED_FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    OUTPUT_NOTEBOOK.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
