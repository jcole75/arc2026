#!/usr/bin/env python3
"""Own one frozen vLLM container for a shared-job supervisor.

The supervisor invokes this process with an explicit server specification.
Readiness has no wall deadline. SIGTERM requests shutdown of this container
only, and the wrapper stays alive until Docker confirms that it stopped.
No existing experiment uses this wrapper implicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from urllib.request import urlopen


try:
    from run_rlm_mixed_helper_gpu_smoke import _atomic_json, source_mounts
except ModuleNotFoundError:
    from scripts.run_rlm_mixed_helper_gpu_smoke import _atomic_json, source_mounts


SCHEMA = "opencode-owned-shared-server-v1"


def fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create_command(spec, source, run_id):  # noqa: PLR0912
    """Derive the same serving limits as the frozen public reference."""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(spec.get("expected_image", ""))):
        raise ValueError("expected image must be immutable")
    if source.get("Image") != spec["expected_image"]:
        raise ValueError("source image mismatch")
    config = source.get("Config") or {}
    if config.get("Entrypoint") != ["vllm", "serve"]:
        raise ValueError("source entrypoint mismatch")
    if config.get("Cmd") != spec["expected_source_command"]:
        raise ValueError("source command mismatch")
    mounts = source_mounts(source)
    if mounts != spec["expected_mounts"]:
        raise ValueError("source mounts mismatch")
    if spec.get("root_context_size") != 65536 or spec.get("root_output_limit") != 32768:
        raise ValueError("root budget binding mismatch")
    for key, value in {
        "server_context_limit": 262144,
        "max_num_seqs": 15,
        "max_num_batched_tokens": 32768,
        "kv_cache_bytes": 40 * 1024**3,
        "model_id": "qwen38-nvfp4",
    }.items():
        if spec.get(key) != value:
            raise ValueError(f"server spec mismatch: {key}")
    if not isinstance(spec.get("model_port"), int) or not 1024 <= spec["model_port"] <= 65535:
        raise ValueError("invalid model port")
    if spec.get("max_images") != 12:
        raise ValueError("shared vision server requires the tested 12-image admission")
    for value in (run_id, spec["container_name"], spec["source_container"]):
        if (
            not isinstance(value, str)
            or not value
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in value)
        ):
            raise ValueError("invalid ownership name")
    argv = list(config["Cmd"])
    if argv.count("--served-model-name") != 1 or argv[argv.index("--served-model-name") + 1] != spec["model_id"]:
        raise ValueError("source served model mismatch")
    if "--limit-mm-per-prompt" in argv:
        raise ValueError("unexpected existing image admission flag")
    if "--language-model-only" in argv:
        argv.remove("--language-model-only")
    for flag, value in (
        ("--port", spec["model_port"]),
        ("--max-model-len", 262144),
        ("--max-num-seqs", 15),
        ("--max-num-batched-tokens", 32768),
        ("--kv-cache-memory-bytes", 40 * 1024**3),
    ):
        indices = [i for i, item in enumerate(argv) if item == flag]
        if len(indices) != 1 or indices[0] + 1 >= len(argv):
            raise ValueError(f"expected one source flag: {flag}")
        argv[indices[0] + 1] = str(value)
    argv += ["--limit-mm-per-prompt", json.dumps({"image": {"count": 12, "width": 1024, "height": 1024}, "video": 0})]
    command = [
        "sudo",
        "docker",
        "create",
        "--name",
        spec["container_name"],
        "--gpus",
        "all",
        "--ipc",
        "host",
        "--network",
        "host",
        "--entrypoint",
        "vllm",
    ]
    for key, value in {
        "arc.shared.schema": SCHEMA,
        "arc.shared.run_id": run_id,
        "arc.shared.fingerprint": fingerprint(spec),
    }.items():
        command += ["--label", f"{key}={value}"]
    for mount in mounts:
        command += ["-v", f"{mount['source']}:{mount['destination']}:ro"]
    for value in config.get("Env") or []:
        if value.startswith(("VLLM_", "HF_HUB_OFFLINE=", "TRANSFORMERS_OFFLINE=")):
            command += ["-e", value]
    return [*command, source["Image"], "serve", *argv]


def docker_inspect(identity):
    result = subprocess.run(["sudo", "docker", "inspect", identity], capture_output=True, text=True, timeout=10)
    if result.returncode:
        if "No such object" in result.stderr or "No such container" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip() or "Docker inspection failed")
    rows = json.loads(result.stdout)
    if len(rows) != 1:
        raise RuntimeError("ambiguous Docker inspection")
    return rows[0]


def owns(state, spec, run_id):
    labels = (state.get("Config") or {}).get("Labels") or {}
    return (
        labels.get("arc.shared.schema") == SCHEMA
        and labels.get("arc.shared.run_id") == run_id
        and labels.get("arc.shared.fingerprint") == fingerprint(spec)
    )


def health(port, model_id):
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
        pass
    with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
        models = json.load(response)
    return model_id in [row.get("id") for row in models.get("data", [])]


def cleanup(spec, run_id, identity, inspect, command, *, pause=time.sleep):
    """Retry transient cleanup errors, then report explicitly if unconfirmed."""
    errors = []
    for attempt in range(3):
        try:
            state = inspect(identity)
            if state is None:
                return {"status": "absent", "shutdown_confirmed": True, "errors": errors}
            if not owns(state, spec, run_id):
                return {"status": "ownership_mismatch", "shutdown_confirmed": False, "errors": errors}
            target = state.get("Id") or identity
            if (state.get("State") or {}).get("Running"):
                command(["sudo", "docker", "stop", "--time", "30", target])
            final = inspect(target)
            if final is not None and (final.get("State") or {}).get("Running"):
                raise RuntimeError("Docker still reports the owned container running")
            return {"status": "stopped", "id": target, "shutdown_confirmed": True, "errors": errors}
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            if attempt < 2:
                pause(0.1)
    return {"status": "cleanup_unconfirmed", "shutdown_confirmed": False, "errors": errors}


def run(spec, run_id, output, stop_event, *, inspect=docker_inspect, command=None, probe=health, pause=None):  # noqa: PLR0912
    """Return only after the owned container is stopped; preserve its receipt."""
    command = command or (
        lambda argv: subprocess.run(argv, capture_output=True, text=True, check=True, timeout=45).stdout.strip()
    )
    pause = pause or (lambda: stop_event.wait(2))
    output = Path(output)
    # The supervisor creates the readiness marker's parent in advance.
    # An exclusive startup receipt still prevents two wrappers sharing it.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise RuntimeError("owned server output is not empty")
    with (output / "WRAPPER_STARTED.json").open("x") as handle:
        json.dump({"run_id": run_id, "fingerprint": fingerprint(spec), "started_unix": time.time()}, handle)
    name = spec["container_name"]
    created = False
    creation_attempted = False
    identity = name
    ready = False
    started = time.time()
    try:
        if inspect(name) is not None:
            raise RuntimeError("refusing to reuse an existing container")
        source = inspect(spec["source_container"])
        if source is None:
            raise RuntimeError("source container missing")
        argv = create_command(spec, source, run_id)
        _atomic_json(
            output / "CREATE_COMMAND.json",
            {
                "argv": argv,
                "fingerprint": fingerprint(spec),
                "argv_sha256": hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode()).hexdigest(),
            },
        )
        if stop_event.is_set():
            _atomic_json(output / "CANCELLED_BEFORE_CREATE.json", {"observed_unix": time.time()})
            return
        creation_attempted = True
        identity = command(argv)
        if not isinstance(identity, str) or not identity or any(c not in "0123456789abcdef" for c in identity):
            raise RuntimeError("Docker create returned an invalid container ID")
        created = True
        _atomic_json(output / "CONTAINER_CREATED.json", {"id": identity, "run_id": run_id, "started_unix": started})
        if stop_event.is_set():
            return
        command(["sudo", "docker", "start", identity])
        while not stop_event.is_set():
            try:
                state = inspect(identity)
            except Exception as exc:
                _atomic_json(
                    output / "STATUS.json",
                    {"status": "observation_unavailable", "error": str(exc), "observed_unix": time.time()},
                )
                pause()
                continue
            if state is None or not owns(state, spec, run_id):
                raise RuntimeError("owned container missing or ownership changed")
            if not (state.get("State") or {}).get("Running"):
                raise RuntimeError("owned model container exited")
            try:
                healthy = probe(spec["model_port"], spec["model_id"])
            except Exception:
                healthy = False
            if healthy and not ready:
                ready = True
                _atomic_json(
                    output / "READY.json", {"id": identity, "ready_unix": time.time(), "started_unix": started}
                )
            _atomic_json(
                output / "STATUS.json",
                {
                    "status": "ready" if healthy else "waiting_for_health",
                    "observed_unix": time.time(),
                    "ever_ready": ready,
                },
            )
            pause()
    except BaseException as exc:
        _atomic_json(
            output / "FAILED.json",
            {"error": f"{type(exc).__name__}: {exc}", "observed_unix": time.time(), "ever_ready": ready},
        )
        raise
    finally:
        # A create response could be lost after Docker created the object.
        # A name lookup is allowed only with this exact run/spec ownership.
        if creation_attempted:
            result = cleanup(spec, run_id, identity if created else name, inspect, command)
            result.update(observed_unix=time.time(), ever_ready=ready)
            path = output / ("STOPPED.json" if result["shutdown_confirmed"] else "CLEANUP_UNCONFIRMED.json")
            _atomic_json(path, result)
            if not result["shutdown_confirmed"]:
                raise RuntimeError(f"owned container cleanup unconfirmed; see {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--expected-fingerprint", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if fingerprint(spec) != args.expected_fingerprint:
        raise ValueError("server spec fingerprint mismatch")
    event = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: event.set())
    run(spec, args.run_id, args.output, event)


if __name__ == "__main__":
    main()
