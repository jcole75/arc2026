#!/usr/bin/env python3
"""Probe Qwen3.8 FP8 serving topologies on the exact Kaggle L4x4 runtime."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


WORK = Path("/kaggle/working")
RUNTIME_TARGET = Path("/tmp/vllm-runtime")
CUDA_LINK_DIR = Path("/tmp/cuda-link")
OUTPUT = WORK / "fp8_gpu_probe.json"
MODEL_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
SERVER_PORTS = (8000, 8001)
PROBE_MODE_ENV = "ARC_FP8_PROBE_MODE"
MATCHED_TP2X2_32K_C4_MODE = "tp2x2-32k-c4"


def command(
    command: list[str], *, timeout: int = 60, env: dict[str, str] | None = None
) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "returncode": result.returncode,
        "stdout": result.stdout[-20_000:],
        "stderr": result.stderr[-20_000:],
    }


def find_runtime() -> Path:
    matches = sorted(Path("/kaggle/input").glob("**/runtime-manifest.json"))
    for manifest in matches:
        payload = json.loads(manifest.read_text())
        if payload.get("dataset_id") == "jcole75/qwen38-vllm026-cu13-runtime-py312":
            return manifest.parent
    raise RuntimeError(f"pinned runtime dataset not found; manifests={matches}")


def find_model() -> Path:
    candidates = []
    for config in sorted(Path("/kaggle/input").glob("**/config.json")):
        try:
            payload = json.loads(config.read_text())
        except Exception:
            continue
        architectures = payload.get("architectures") or []
        if any(
            str(value)
            in {
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForConditionalGeneration",
            }
            for value in architectures
        ):
            candidates.append(config.parent)
    if len(candidates) != 1:
        raise RuntimeError(f"expected one Qwen3.8 FP8 model root, found {candidates}")
    return candidates[0]


def install_runtime(runtime: Path) -> dict[str, Any]:
    started = time.time()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(runtime),
            "--requirement",
            str(runtime / "requirements-lock.txt"),
            "--target",
            str(RUNTIME_TARGET),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    return {
        "returncode": result.returncode,
        "seconds": round(time.time() - started, 3),
        "stdout": result.stdout[-20_000:],
        "stderr": result.stderr[-20_000:],
    }


def prepare_cuda_link_bridge() -> dict[str, Any]:
    """Expose the versioned Kaggle driver library to FlashInfer's JIT linker."""
    candidates = [
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
        Path("/usr/lib64/libcuda.so.1"),
        Path("/usr/local/nvidia/lib64/libcuda.so.1"),
        Path("/usr/local/cuda/compat/libcuda.so.1"),
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        discovered = sorted(Path("/usr").glob("**/libcuda.so.1"))
        source = next((path for path in discovered if path.is_file()), None)
    if source is None:
        raise RuntimeError("Kaggle CUDA driver library libcuda.so.1 was not found")
    CUDA_LINK_DIR.mkdir(parents=True, exist_ok=True)
    link = CUDA_LINK_DIR / "libcuda.so"
    link.unlink(missing_ok=True)
    link.symlink_to(source)
    return {
        "source": str(source),
        "bridge": str(link),
        "source_bytes": source.stat().st_size,
        "bridge_resolves_to": str(link.resolve()),
    }


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def wait_server(port: int, process: subprocess.Popen[str], timeout: int = 1200) -> dict[str, Any]:
    started = time.time()
    last_error = None
    while time.time() - started < timeout:
        if process.poll() is not None:
            return {"ready": False, "returncode": process.returncode, "error": "server exited"}
        try:
            models = request_json(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return {
                "ready": True,
                "seconds": round(time.time() - started, 3),
                "models": models,
            }
        except (OSError, URLError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(5)
    return {"ready": False, "error": f"health timeout: {last_error}"}


def server_command(
    model: Path,
    replica: int,
    *,
    speculative_tokens: int = 0,
    tensor_parallel_size: int = 2,
    max_model_len: int = 16384,
    max_num_seqs: int = 8,
) -> list[str]:
    port = SERVER_PORTS[replica]
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "qwen38-27b-fp8",
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
        "--kv-cache-dtype",
        "auto",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--language-model-only",
    ]
    if speculative_tokens:
        args.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "mtp",
                        "num_speculative_tokens": speculative_tokens,
                    },
                    separators=(",", ":"),
                ),
            ]
        )
    return args


def launch_server(
    model: Path,
    replica: int,
    *,
    label: str,
    speculative_tokens: int = 0,
    tensor_parallel_size: int = 2,
    max_model_len: int = 16384,
    max_num_seqs: int = 8,
) -> tuple[subprocess.Popen[str], Path]:
    log_path = WORK / f"fp8-{label}-replica{replica}.log"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(RUNTIME_TARGET),
            "CUDA_VISIBLE_DEVICES": ",".join(
                str(tensor_parallel_size * replica + offset)
                for offset in range(tensor_parallel_size)
            ),
            "HF_HOME": str(WORK / "hf-cache"),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
            # FlashInfer 0.6.14 JIT-links sampling.so with `-lcuda`.  Kaggle's
            # image exposes the live driver as libcuda.so.1 but omits the
            # unversioned development symlink.  LIBRARY_PATH is consumed by
            # the compiler driver during JIT linking; LD_LIBRARY_PATH keeps
            # the same bridge available to the dynamic loader.
            "LIBRARY_PATH": ":".join(
                filter(None, (str(CUDA_LINK_DIR), env.get("LIBRARY_PATH", "")))
            ),
            "LD_LIBRARY_PATH": ":".join(
                filter(None, (str(CUDA_LINK_DIR), env.get("LD_LIBRARY_PATH", "")))
            ),
        }
    )
    log_handle = log_path.open("w")
    process = subprocess.Popen(
        server_command(
            model,
            replica,
            speculative_tokens=speculative_tokens,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
        ),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    log_handle.close()
    return process, log_path


def accepted_completion(content: Any, ordinal: int) -> bool:
    """Accept a compact JSON response, including an optional Markdown fence."""
    if not isinstance(content, str):
        return False
    candidate = content.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    with suppress(ValueError, TypeError):
        parsed = json.loads(candidate)
        return bool(
            isinstance(parsed, dict)
            and int(parsed.get("ordinal")) == ordinal
            and int(parsed.get("checksum")) == ordinal * 17 + 3
        )
    return False


def one_completion(port: int, ordinal: int) -> dict[str, Any]:
    prompt = (
        "Return a compact JSON object with keys ordinal and checksum. "
        f"ordinal={ordinal}; checksum={ordinal * 17 + 3}. Do not use tools."
    )
    started = time.time()
    response = request_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": "qwen38-27b-fp8",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=300,
    )
    message = (response.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content")
    return {
        "port": port,
        "ordinal": ordinal,
        "seconds": round(time.time() - started, 3),
        "usage": response.get("usage"),
        "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason"),
        "content": content,
        "reasoning_content": message.get("reasoning_content"),
        "accepted": accepted_completion(content, ordinal),
    }


def stop_server(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except Exception:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def run_topology(
    model: Path,
    *,
    label: str,
    speculative_tokens: int = 0,
    replica_count: int = 2,
    tensor_parallel_size: int = 2,
    max_model_len: int = 16384,
    max_num_seqs: int = 8,
) -> dict[str, Any]:
    """Load a fixed four-L4 topology and measure one saturated request batch."""
    if replica_count * tensor_parallel_size != 4:
        raise ValueError("probe topology must consume exactly four L4 GPUs")
    ports = SERVER_PORTS[:replica_count]
    result: dict[str, Any] = {
        "label": label,
        "speculative_tokens": speculative_tokens,
        "replica_count": replica_count,
        "tensor_parallel_size": tensor_parallel_size,
        "max_model_len": max_model_len,
        "max_num_seqs_per_replica": max_num_seqs,
        "global_max_num_seqs": replica_count * max_num_seqs,
        "started_unix": time.time(),
        "server_commands": [
            server_command(
                model,
                replica,
                speculative_tokens=speculative_tokens,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
            )
            for replica in range(replica_count)
        ],
    }
    processes: list[subprocess.Popen[str]] = []
    logs: list[Path] = []
    try:
        for replica in range(replica_count):
            process, log = launch_server(
                model,
                replica,
                label=label,
                speculative_tokens=speculative_tokens,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
            )
            processes.append(process)
            logs.append(log)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(wait_server, port, process): port
                for port, process in zip(ports, processes, strict=True)
            }
            result["server_health"] = {
                str(futures[future]): future.result()
                for future in as_completed(futures)
            }
        if not all(row.get("ready") for row in result["server_health"].values()):
            raise RuntimeError("one or more FP8 replicas failed health")
        workload_started = time.time()
        completions = []
        expected_requests = replica_count * max_num_seqs
        with ThreadPoolExecutor(max_workers=expected_requests) as executor:
            futures = [
                executor.submit(one_completion, port, ordinal)
                for port in ports
                for ordinal in range(max_num_seqs)
            ]
            for future in as_completed(futures):
                completions.append(future.result())
        workload_seconds = time.time() - workload_started
        completion_tokens = sum(
            int((row.get("usage") or {}).get("completion_tokens") or 0)
            for row in completions
        )
        accepted_count = sum(bool(row.get("accepted")) for row in completions)
        result["workload"] = {
            "seconds": round(workload_seconds, 3),
            "request_count": len(completions),
            "accepted_count": accepted_count,
            "completion_tokens": completion_tokens,
            "aggregate_completion_tokens_per_second": (
                completion_tokens / workload_seconds if workload_seconds else None
            ),
            "responses": sorted(
                completions, key=lambda row: (row["port"], row["ordinal"])
            ),
        }
        if len(completions) != expected_requests or accepted_count != expected_requests:
            raise RuntimeError(
                f"synthetic acceptance failed: {accepted_count}/{len(completions)}"
            )
        result["success"] = True
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for process in processes:
            stop_server(process)
        result["after"] = {
            "nvidia_smi": command(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader",
                ]
            ),
            "server_logs": {
                log.name: log.read_text(errors="replace")[-100_000:]
                for log in logs
                if log.is_file()
            },
        }
        result["finished_unix"] = time.time()
        result["elapsed_seconds"] = round(
            result["finished_unix"] - result["started_unix"], 3
        )
    return result


def main() -> int:
    # The historical full matrix is already archived.  Default new Kaggle
    # pushes to the one missing context/concurrency-matched measurement so an
    # accidental retry cannot spend quota repeating the baseline/MTP/TP4 arms.
    probe_mode = os.environ.get(
        PROBE_MODE_ENV, MATCHED_TP2X2_32K_C4_MODE
    ).strip().lower()
    if probe_mode not in {"full", MATCHED_TP2X2_32K_C4_MODE}:
        raise ValueError(
            f"unsupported {PROBE_MODE_ENV}={probe_mode!r}; expected full or "
            f"{MATCHED_TP2X2_32K_C4_MODE}"
        )
    payload: dict[str, Any] = {
        "format_version": 1,
        "model_revision": MODEL_REVISION,
        "probe_mode": probe_mode,
        "topology": (
            "2 independent replicas x TP2 x 4 sequences x 32K context"
            if probe_mode == MATCHED_TP2X2_32K_C4_MODE
            else "2 independent replicas x TP2 x 8 sequences x 16K context"
        ),
        "started_unix": time.time(),
        "before": {
            "nvidia_smi": command(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            )
        },
    }
    try:
        runtime = find_runtime()
        model = find_model()
        payload["runtime_root"] = str(runtime)
        payload["model_root"] = str(model)
        payload["runtime_manifest"] = json.loads((runtime / "runtime-manifest.json").read_text())
        payload["install"] = install_runtime(runtime)
        if payload["install"]["returncode"] != 0:
            raise RuntimeError("offline runtime installation failed")
        payload["cuda_link_bridge"] = prepare_cuda_link_bridge()
        import_env = os.environ.copy()
        import_env["PYTHONPATH"] = str(RUNTIME_TARGET)
        payload["post_install"] = command(
            [
                sys.executable,
                "-c",
                (
                    "import torch,transformers,vllm,json;"
                    "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
                    "'cuda_available':torch.cuda.is_available(),"
                    "'transformers':transformers.__version__,'vllm':vllm.__version__}))"
                ),
            ],
            timeout=180,
            env=import_env,
        )
        if probe_mode == MATCHED_TP2X2_32K_C4_MODE:
            payload["tp2x2_32k_c4"] = run_topology(
                model,
                label="tp2x2-32k-c4",
                replica_count=2,
                tensor_parallel_size=2,
                max_model_len=32768,
                max_num_seqs=4,
            )
            if not payload["tp2x2_32k_c4"].get("success"):
                raise RuntimeError("matched TP2x2 32K/c4 topology failed")
            payload["success"] = True
            return 0

        payload["baseline"] = run_topology(model, label="baseline")
        if not payload["baseline"].get("success"):
            raise RuntimeError("baseline FP8 topology failed")
        # MTP is a challenger, not part of the basic FP8 viability gate.  Its
        # failure is recorded without discarding a working baseline runtime.
        time.sleep(10)
        payload["mtp_k1"] = run_topology(
            model, label="mtp-k1", speculative_tokens=1
        )
        baseline_rate = (payload["baseline"].get("workload") or {}).get(
            "aggregate_completion_tokens_per_second"
        )
        mtp_rate = (payload["mtp_k1"].get("workload") or {}).get(
            "aggregate_completion_tokens_per_second"
        )
        payload["mtp_k1_synthetic_speed_ratio"] = (
            mtp_rate / baseline_rate
            if isinstance(mtp_rate, (int, float))
            and isinstance(baseline_rate, (int, float))
            and baseline_rate > 0
            else None
        )
        # TP=4 is a latency/context challenger: it halves global sequence
        # width versus TP2x2 but doubles the ARC context envelope to 32K while
        # retaining eight simultaneous tasks.  Its failure must not discard a
        # working TP2x2 baseline.
        time.sleep(10)
        payload["tp4_32k_c8"] = run_topology(
            model,
            label="tp4-32k-c8",
            replica_count=1,
            tensor_parallel_size=4,
            max_model_len=32768,
            max_num_seqs=8,
        )
        if payload["tp4_32k_c8"].get("success"):
            time.sleep(10)
            payload["tp4_32k_c8_mtp_k1"] = run_topology(
                model,
                label="tp4-32k-c8-mtp-k1",
                speculative_tokens=1,
                replica_count=1,
                tensor_parallel_size=4,
                max_model_len=32768,
                max_num_seqs=8,
            )
        else:
            payload["tp4_32k_c8_mtp_k1"] = {
                "success": False,
                "skipped": True,
                "error": "TP4 32K/c8 baseline failed",
            }
        tp4_rate = (payload["tp4_32k_c8"].get("workload") or {}).get(
            "aggregate_completion_tokens_per_second"
        )
        payload["tp4_32k_c8_vs_tp2x2_16k_c16_synthetic_speed_ratio"] = (
            tp4_rate / baseline_rate
            if isinstance(tp4_rate, (int, float))
            and isinstance(baseline_rate, (int, float))
            and baseline_rate > 0
            else None
        )
        tp4_mtp_rate = (
            (payload["tp4_32k_c8_mtp_k1"].get("workload") or {}).get(
                "aggregate_completion_tokens_per_second"
            )
        )
        payload["tp4_32k_mtp_k1_synthetic_speed_ratio"] = (
            tp4_mtp_rate / tp4_rate
            if isinstance(tp4_mtp_rate, (int, float))
            and isinstance(tp4_rate, (int, float))
            and tp4_rate > 0
            else None
        )
        payload["success"] = True
    except Exception as exc:
        payload["success"] = False
        payload["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        payload["after"] = {
            "nvidia_smi": command(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader",
                ]
            ),
        }
        payload["finished_unix"] = time.time()
        payload["elapsed_seconds"] = round(
            payload["finished_unix"] - payload["started_unix"], 3
        )
        OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(OUTPUT.read_text(), flush=True)
    return 0 if payload.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
