#!/usr/bin/env python3
"""Measure four-slot Qwen3.8 Q4 context ceilings on one Kaggle L4.

The production notebook runs one independent llama.cpp server per L4.  A
single-GPU probe is therefore sufficient to test the per-server memory shape.
The probe never enables llama.cpp fitting or CPU offload: reported slot context
must equal the requested aggregate context divided across exactly four slots.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any
from urllib import request


INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
OUTPUT = WORK / "q4_context_probe.json"
MODEL_BYTES = 17_923_394_624
MODEL_SHA256 = "bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372"
MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"
PORT = 8085
PARALLEL = 4
CONFIGS = (
    ("ctx16k_c4", 65_536),
    ("ctx28k_c4", 114_688),
    ("ctx30k_c4", 122_880),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(
    argv: list[str],
    timeout: int = 60,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
        return {
            "returncode": completed.returncode,
            "stdout": completed.stdout[-20_000:],
            "stderr": completed.stderr[-20_000:],
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    encoded = None if payload is None else json.dumps(payload).encode()
    req = request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="GET" if encoded is None else "POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def verified_runtime() -> tuple[Path, dict[str, Any], dict[str, Path]]:
    candidates: list[tuple[Path, dict[str, Any], dict[str, Path]]] = []
    for manifest_path in sorted(INPUT.rglob("runtime-manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            continue
        assets = manifest.get("assets")
        if manifest.get("format_version") != 2 or not isinstance(assets, dict):
            continue
        if "llama-server" not in assets:
            continue
        resolved: dict[str, Path] = {}
        for name, record in assets.items():
            path = manifest_path.parent / name
            if (
                not isinstance(record, dict)
                or not path.is_file()
                or path.is_symlink()
                or path.stat().st_size != record.get("bytes")
                or sha256(path) != record.get("sha256")
            ):
                break
            resolved[name] = path
        else:
            candidates.append((manifest_path, manifest, resolved))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one verified llama runtime, found {len(candidates)}")
    return candidates[0]


def find_model() -> Path:
    matches = sorted(INPUT.rglob("Qwen3.8-27B-UD-Q4_K_XL.gguf"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one Q4_K_XL model, found {len(matches)}")
    model = matches[0]
    if model.stat().st_size != MODEL_BYTES:
        raise RuntimeError(f"unexpected model bytes: {model.stat().st_size}")
    actual_sha = sha256(model)
    if actual_sha != MODEL_SHA256:
        raise RuntimeError(f"unexpected model SHA-256: {actual_sha}")
    return model


def stage_runtime(assets: dict[str, Path]) -> tuple[Path, str]:
    # Keep the immutable Kaggle output small: the staged runtime is disposable
    # and only the JSON result plus concise server logs belong in /working.
    destination = Path("/tmp/q4-runtime")
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in assets.items():
        if name == "llama-server" or name.startswith("lib"):
            shutil.copy2(source, destination / name)
    server = destination / "llama-server"
    server.chmod(server.stat().st_mode | 0o111)
    dependency_lib_dirs = sorted(
        path
        for root in (Path("/usr/local/lib"), Path("/opt/conda/lib"))
        if root.is_dir()
        for pattern in (
            "python*/dist-packages/nvidia/*/lib",
            "python*/site-packages/nvidia/*/lib",
        )
        for path in root.glob(pattern)
        if path.is_dir()
    )
    library_path = ":".join(
        [
            str(destination),
            *(str(path) for path in dependency_lib_dirs),
            os.environ.get("LD_LIBRARY_PATH", ""),
        ]
    ).rstrip(":")
    return server, library_path


def representative_prompt() -> tuple[str, dict[str, Any]]:
    challenge_matches = sorted(INPUT.rglob("arc-agi-2_evaluation_holdout30_challenges.json"))
    if not challenge_matches:
        prompt = (
            "Analyze an ARC transformation carefully. Consider objects, colors, geometry, "
            "and invariants. Do not call tools. Continue until the token limit. " * 300
        )
        return prompt, {"source": "synthetic_fallback"}
    challenges = json.loads(challenge_matches[0].read_text())
    task_ids = (
        "221dfab4", "2d0172a1", "332f06d7", "446ef5d2", "53fb4810",
        "581f7754", "7666fa5d", "78332cb0", "7b0280bc", "88bcf3b4",
        "8f215267", "9bbf930d", "b6f77b65", "dd6b8c4b", "e12f9a14",
    )
    visible = {task_id: challenges[task_id] for task_id in task_ids}
    task_id, task = max(visible.items(), key=lambda item: len(json.dumps(item[1])))
    label_free_task = {
        "train": task.get("train", []),
        "test": [{"input": row.get("input")} for row in task.get("test", [])],
    }
    prompt = (
        "Infer one shared ARC transform from the training pairs. Think deeply about the "
        "rule and describe executable Python, but do not call tools or provide a final grid.\n"
        + json.dumps(label_free_task, separators=(",", ":"))
    )
    return prompt, {
        "source": str(challenge_matches[0]),
        "task_id": task_id,
        "prompt_bytes": len(prompt.encode()),
    }


def gpu_memory() -> dict[str, Any]:
    result = command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    return result


def one_completion(prompt: str, ordinal: int) -> dict[str, Any]:
    started = time.time()
    response = request_json(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": prompt + f"\nReplica ordinal: {ordinal}."}],
            "temperature": 0.0,
            "max_tokens": 512,
            "seed": 0,
        },
        timeout=600,
    )
    usage = response.get("usage") or {}
    choices = response.get("choices") or []
    message = choices[0].get("message") or {} if choices else {}
    text = str(message.get("reasoning_content") or "") + str(message.get("content") or "")
    return {
        "ordinal": ordinal,
        "seconds": round(time.time() - started, 3),
        "usage": usage,
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "response_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "response_bytes": len(text.encode()),
    }


def stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except Exception:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def run_config(
    server: Path,
    model: Path,
    library_path: str,
    prompt: str,
    *,
    label: str,
    aggregate_context: int,
) -> dict[str, Any]:
    expected_slot_context = aggregate_context // PARALLEL
    log_path = WORK / f"{label}.server.log"
    command_line = [
        str(server), "--model", str(model), "--host", "127.0.0.1", "--port", str(PORT),
        "--alias", MODEL_ID, "--ctx-size", str(aggregate_context), "--parallel", str(PARALLEL),
        "--n-gpu-layers", "999", "--flash-attn", "on", "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0", "--batch-size", "2048", "--ubatch-size", "512",
        "--threads", "4", "--cont-batching", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--temp", "1.0", "--top-p", "0.95",
        "--top-k", "20", "--min-p", "0.0", "--repeat-penalty", "1.0",
        "--presence-penalty", "0.0", "--offline", "--jinja", "--reasoning", "on",
        "--reasoning-format", "deepseek", "--reasoning-effort", "xhigh",
        "--reasoning-budget", "8192", "--no-reasoning-preserve",
    ]
    result: dict[str, Any] = {
        "label": label,
        "aggregate_context": aggregate_context,
        "parallel": PARALLEL,
        "expected_slot_context": expected_slot_context,
        "command": command_line,
        "started_unix": time.time(),
    }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = library_path
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command_line,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            start_new_session=True,
        )
    try:
        ready_started = time.time()
        while time.time() - ready_started < 1200:
            if process.poll() is not None:
                raise RuntimeError(f"server exited during startup with {process.returncode}")
            try:
                request_json(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError("server startup timeout")
        result["startup_seconds"] = round(time.time() - ready_started, 3)
        slots = request_json(f"http://127.0.0.1:{PORT}/slots", timeout=10)
        slot_contexts = [int(row.get("n_ctx") or 0) for row in slots]
        if len(slot_contexts) != PARALLEL or slot_contexts != [expected_slot_context] * PARALLEL:
            raise RuntimeError(f"slot context mismatch: {slot_contexts}")
        result["slots"] = slots
        result["props"] = request_json(f"http://127.0.0.1:{PORT}/props", timeout=10)
        result["gpu_idle"] = gpu_memory()
        workload_started = time.time()
        with ThreadPoolExecutor(max_workers=PARALLEL) as executor:
            completions = list(executor.map(lambda ordinal: one_completion(prompt, ordinal), range(PARALLEL)))
        workload_seconds = time.time() - workload_started
        tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in completions)
        result["workload"] = {
            "seconds": round(workload_seconds, 3),
            "completion_tokens": tokens,
            "aggregate_completion_tokens_per_second": tokens / workload_seconds if workload_seconds else None,
            "responses": completions,
        }
        result["gpu_after_workload"] = gpu_memory()
        result["success"] = True
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop_process(process)
        result["server_log_tail"] = log_path.read_text(errors="replace")[-100_000:]
        result["finished_unix"] = time.time()
        result["elapsed_seconds"] = round(result["finished_unix"] - result["started_unix"], 3)
    return result


def main() -> int:
    payload: dict[str, Any] = {
        "format_version": 1,
        "model_id": MODEL_ID,
        "model_expected_sha256": MODEL_SHA256,
        "configs": [],
        "started_unix": time.time(),
        "before": gpu_memory(),
    }
    try:
        manifest_path, manifest, assets = verified_runtime()
        model = find_model()
        server, library_path = stage_runtime(assets)
        probe_env = os.environ.copy()
        probe_env["LD_LIBRARY_PATH"] = library_path
        probe = command([str(server), "--version"], timeout=60, env=probe_env)
        if probe.get("returncode") != 0:
            raise RuntimeError(f"llama-server linkage probe failed: {probe}")
        prompt, prompt_meta = representative_prompt()
        payload.update(
            {
                "runtime_manifest": str(manifest_path),
                "runtime_manifest_sha256": sha256(manifest_path),
                "runtime_commit": manifest.get("llama_commit"),
                "model": str(model),
                "model_sha256": MODEL_SHA256,
                "prompt": prompt_meta,
                "server_version": probe,
            }
        )
        for label, aggregate_context in CONFIGS:
            payload["configs"].append(
                run_config(
                    server,
                    model,
                    library_path,
                    prompt,
                    label=label,
                    aggregate_context=aggregate_context,
                )
            )
            time.sleep(10)
        successful = [row for row in payload["configs"] if row.get("success")]
        if not successful:
            raise RuntimeError("no four-slot configuration succeeded")
        payload["recommended"] = max(
            successful,
            key=lambda row: int(row["expected_slot_context"]),
        )["label"]
        payload["success"] = True
    except Exception as exc:
        payload["success"] = False
        payload["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        payload["after"] = gpu_memory()
        payload["finished_unix"] = time.time()
        payload["elapsed_seconds"] = round(payload["finished_unix"] - payload["started_unix"], 3)
        OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(OUTPUT.read_text(), flush=True)
    return 0 if payload.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
