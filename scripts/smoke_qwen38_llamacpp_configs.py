#!/usr/bin/env python3
"""Start matched llama.cpp configurations and measure speed plus GPU memory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_qwen38_server import DEFAULT_PROMPT, run_concurrency_trial  # noqa: E402


CONFIGS = {
    "q8_ctx65k_mtp2": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    # Keep the production model/KV/MTP contract fixed while isolating runtime
    # scheduling options that should not alter model arithmetic.  These arms
    # still have to pass the exact response SHA gate before promotion.
    "q8_ctx65k_mtp2_backend_sampling": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
        "server_args": ["--backend-sampling"],
    },
    "q8_ctx65k_mtp2_graph_opt": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
        "environment": {"GGML_CUDA_GRAPH_OPT": "1"},
    },
    "q8_ctx65k_mtp2_backend_sampling_graph_opt": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
        "server_args": ["--backend-sampling"],
        "environment": {"GGML_CUDA_GRAPH_OPT": "1"},
    },
    # Two full 65,536-token slots on one L4.  The server divides --ctx-size
    # across --parallel slots, so the aggregate context must be doubled rather
    # than silently shrinking each request to 32K.
    "q8_ctx131k_mtp2": {
        "context": 131072,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    # Two fully GPU-resident slots with a shorter per-slot ceiling.  These are
    # coverage experiments, not drop-in replacements for the 65,536-token
    # production contract, and must be judged by completed ARC tasks per wall
    # clock plus a matched score/truncation audit.
    "q8_ctx98k_mtp2": {
        "context": 98304,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx114k_mtp2": {
        "context": 114688,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    # Quantized-KV diagnostics that retain two full 65,536-token slots.  They
    # are quality-changing arms and cannot pass the exact-response gate by
    # assumption; promotion requires a matched ARC holdout.
    "q5_ctx131k_mtp2": {
        "context": 131072,
        "cache_k": "q5_1",
        "cache_v": "q5_1",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    "q4_ctx131k_mtp2": {
        "context": 131072,
        "cache_k": "q4_0",
        "cache_v": "q4_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    # Preserve both 65,536-token slots and all sampling/KV settings, but let
    # llama.cpp move the minimum number of layers to CPU when a 24 GB L4 cannot
    # hold the second full-context MTP cache.  This is useful only if measured
    # aggregate throughput still beats the fully offloaded single-slot arm.
    "q8_ctx131k_mtp2_fit": {
        "context": 131072,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
        "n_gpu_layers": None,
        "fit_target": 256,
    },
    "q8_ctx65k_mtp1": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 1,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx65k_mtp3": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 3,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx65k_mtp4": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 4,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx65k_mtp2_ub256": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 256,
    },
    "q8_ctx65k_mtp2_ub1024": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 1024,
    },
    "q4_ctx65k_mtp2": {
        "context": 65536,
        "cache_k": "q4_0",
        "cache_v": "q4_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx65k_no_mtp": {
        "context": 65536,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 0,
        "batch": 2048,
        "ubatch": 512,
    },
    "q8_ctx49k_mtp2": {
        "context": 49152,
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "mtp": 2,
        "batch": 2048,
        "ubatch": 512,
    },
}


def gpu_memory_mib(gpu: int) -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.strip().splitlines()[0])


def wait_ready(endpoint: str, process: subprocess.Popen, timeout: float) -> float:
    started = time.perf_counter()
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}")
        try:
            with request.urlopen(endpoint + "/v1/models", timeout=2) as response:
                if response.status == 200:
                    return time.perf_counter() - started
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"server did not become ready within {timeout}s")


def require_port_free(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"refusing to reuse active server port {port}")


def server_command(args: argparse.Namespace, config: dict) -> list[str]:
    command = [
        str(args.llama_server),
        "--model", str(args.model),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--alias", args.model_id,
        "--ctx-size", str(config["context"]),
        "--flash-attn", "on",
        "--cache-type-k", config["cache_k"],
        "--cache-type-v", config["cache_v"],
        "--batch-size", str(config.get("batch", 2048)),
        "--ubatch-size", str(config.get("ubatch", 512)),
        "--threads", str(args.threads),
        "--parallel", str(args.parallel),
        "--cont-batching",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--repeat-penalty", "1.0",
        "--presence-penalty", "0.0",
        "--offline",
        "--jinja",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--reasoning-effort", "xhigh",
        "--reasoning-budget", "16384",
        "--no-reasoning-preserve",
    ]
    n_gpu_layers = config.get("n_gpu_layers", 999)
    if n_gpu_layers is not None:
        command.extend(["--n-gpu-layers", str(n_gpu_layers)])
    if config.get("fit_target") is not None:
        command.extend(["--fit", "on", "--fit-target", str(config["fit_target"])])
    if config["mtp"]:
        command.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(config["mtp"])])
    command.extend(str(value) for value in config.get("server_args", []))
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--configs", default="q8_ctx65k_mtp2,q4_ctx65k_mtp2,q8_ctx65k_no_mtp")
    parser.add_argument("--concurrency", default="1")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--requests-per-worker", type=int, default=1)
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=0,
        help="Unmeasured serial requests per fresh server before timed trials.",
    )
    parser.add_argument(
        "--warmup-max-tokens",
        type=int,
        default=256,
        help="Completion limit for each unmeasured warm-up request.",
    )
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.llama_server.is_file() or not args.model.is_file():
        raise SystemExit("llama-server and model must exist")
    names = [name.strip() for name in args.configs.split(",") if name.strip()]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configurations: {unknown}; choices={sorted(CONFIGS)}")
    concurrency_values = [int(value) for value in args.concurrency.split(",") if value.strip()]
    if args.warmup_requests < 0:
        raise SystemExit("--warmup-requests must be non-negative")
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else DEFAULT_PROMPT
    args.output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"http://127.0.0.1:{args.port}"
    require_port_free(args.port)
    initial_memory = gpu_memory_mib(args.gpu)
    if initial_memory > 1024 and not args.allow_busy_gpu:
        raise SystemExit(
            f"GPU {args.gpu} already uses {initial_memory} MiB; refusing to disturb active work"
        )
    results = []
    for name in names:
        require_port_free(args.port)
        config = CONFIGS[name]
        log_path = args.output_dir / f"{name}.server.log"
        before_mib = gpu_memory_mib(args.gpu)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env.update(
            {
                str(key): str(value)
                for key, value in config.get("environment", {}).items()
            }
        )
        started = time.time()
        with log_path.open("w") as log:
            process = subprocess.Popen(
                server_command(args, config),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        arm = {
            "name": name,
            "config": config,
            "command": server_command(args, config),
            "environment": dict(config.get("environment", {})),
            "server_log": str(log_path),
            "gpu_memory_before_mib": before_mib,
            "trials": [],
        }
        try:
            startup = wait_ready(endpoint, process, args.startup_timeout)
            arm["startup_seconds"] = round(startup, 3)
            arm["gpu_memory_idle_mib"] = gpu_memory_mib(args.gpu)
            if args.warmup_requests:
                warmup = run_concurrency_trial(
                    endpoint=endpoint,
                    model=args.model_id,
                    concurrency=1,
                    requests_per_worker=args.warmup_requests,
                    max_tokens=args.warmup_max_tokens,
                    timeout=args.request_timeout,
                    prompt=prompt,
                )
                arm["warmup"] = warmup
                if warmup["successful_requests"] != warmup["request_count"]:
                    raise RuntimeError("one or more warm-up requests failed")
            for concurrency in concurrency_values:
                arm["trials"].append(
                    run_concurrency_trial(
                        endpoint=endpoint,
                        model=args.model_id,
                        concurrency=concurrency,
                        requests_per_worker=args.requests_per_worker,
                        max_tokens=args.max_tokens,
                        timeout=args.request_timeout,
                        prompt=prompt,
                    )
                )
            arm["ok"] = all(
                trial["successful_requests"] == trial["request_count"]
                for trial in arm["trials"]
            )
        except Exception as exc:
            arm["ok"] = False
            arm["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
            arm["elapsed_seconds"] = round(time.time() - started, 3)
            arm["gpu_memory_after_mib"] = gpu_memory_mib(args.gpu)
        results.append(arm)
        output = {
            "format_version": 1,
            "model": str(args.model),
            "llama_server": str(args.llama_server),
            "gpu": args.gpu,
            "results": results,
        }
        (args.output_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
        print(name, "ok=" + str(arm["ok"]), "idle_mib=" + str(arm.get("gpu_memory_idle_mib")), flush=True)
    return 0 if all(arm["ok"] for arm in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
