#!/usr/bin/env python3
"""Prepare (but never dispatch) the two-seed 27B ARC shadow-screen queue.

The screen configs are the only experiment inputs.  This file freezes their
content hashes, the label-safe runner hash, the qwen38 NVFP4 source-container
identity, and the predecessor gate into a small queue plan.  The companion
``run_arc_shadow_screen_queue_20260909.py`` is the only file that can perform
the later lifecycle actions, and it requires an explicit ``run`` subcommand.

Preparation does not inspect Docker, start a container, contact a model, or
read query labels.  All generated files belong on the 8T volume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping
from urllib.parse import urlsplit


REPO = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/media/jcole75/8T")
DEFAULT_RUNNER = REPO / "scripts/run_arc_shadow_screen_20260909.py"
DEFAULT_SOURCE_PLAN = ARCHIVE / (
    "arc2026-runs/opencode_single_call_teacher_coders_random15_20260909_importfix2/"
    "bundle/PLAN.json"
)
SCHEMA = "arc2-shadow-screen-queue-v1"
MODEL_ID = "qwen38-nvfp4"
MODEL_PORT = 18040
CONCURRENCY = 15
SEEDS = (20260909, 20260910)
PANEL_SHA = "6d8f558ba852863deccdbcec413dae7ec32862efd1e3d32c05b4d1608a070e83"
EXPECTED_IMAGE = "sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d"
REMOTE_HOST = "ubuntu@192.222.56.189"
REMOTE_KEY = "/home/jcole75/.ssh/tpu_key"


class PrepareError(ValueError):
    """Raised when the frozen screen inputs cannot be admitted."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PrepareError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrepareError(f"invalid {label}: {path}: {exc}") from exc


def _under_archive(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_relative_to(ARCHIVE.resolve()):
        raise PrepareError(f"{label} must be under {ARCHIVE}: {path}")
    return path


def _regular(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if path.is_symlink() or not path.is_file():
        raise PrepareError(f"{label} must be a regular file: {path}")
    return path


def _canonical_base_url(value: Any) -> str:
    if not isinstance(value, str):
        raise PrepareError("screen base_url must be a string")
    raw = value.rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or parsed.hostname != "127.0.0.1":
        raise PrepareError(f"screen base_url must use localhost HTTP: {value!r}")
    if parsed.port != MODEL_PORT or parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise PrepareError(f"screen base_url must be 127.0.0.1:{MODEL_PORT} with no query: {value!r}")
    if parsed.path not in {"", "/", "/v1"}:
        raise PrepareError(f"screen base_url has an unexpected path: {value!r}")
    return f"{parsed.scheme}://{parsed.netloc}"


def _load_screen_config(path: Path, expected_seed: int, runner_path: Path) -> dict[str, Any]:
    path = _regular(path, f"screen config seed {expected_seed}")
    config = read_json(path, "screen config")
    if not isinstance(config, Mapping):
        raise PrepareError(f"screen config is not an object: {path}")
    config = dict(config)
    # Delegate structural/panel validation to the frozen runner.  This keeps
    # preparation and execution on exactly the same label-safe contract.
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    try:
        import run_arc_shadow_screen_20260909 as screen
        screen._validate_config(config, path)
    except Exception as exc:
        raise PrepareError(f"screen config failed runner validation: {path}: {exc}") from exc
    if config.get("status") != "prepared":
        raise PrepareError(f"screen config is not prepared: {path}")
    if config.get("seed") != expected_seed:
        raise PrepareError(f"screen seed mismatch in {path}: {config.get('seed')} != {expected_seed}")
    if config.get("model") != MODEL_ID:
        raise PrepareError(f"screen model must be {MODEL_ID}: {path}")
    if config.get("hardware") != "GH200":
        raise PrepareError(f"screen hardware must be GH200: {path}")
    if config.get("concurrency") != CONCURRENCY or config.get("concurrency_reference") != CONCURRENCY:
        raise PrepareError(f"screen concurrency must be {CONCURRENCY}: {path}")
    if config.get("max_candidates_per_query") != 2:
        raise PrepareError(f"screen max_candidates_per_query must be 2: {path}")
    if config.get("panel_sha256") != PANEL_SHA:
        raise PrepareError(f"screen panel hash is not the fixed development panel: {path}")
    if config.get("query_outputs_read") is not False or config.get("solver_code_executed") is not False:
        raise PrepareError(f"screen config is not label-safe: {path}")
    if config.get("shadow_only") is not True or config.get("sorting_or_routing") is not False:
        raise PrepareError(f"screen config is not shadow-only: {path}")
    runner_sha = config.get("runner_sha256")
    actual_runner_sha = sha256_file(runner_path)
    if runner_sha != actual_runner_sha:
        raise PrepareError(
            f"screen runner hash mismatch in {path}: {runner_sha} != current {actual_runner_sha}"
        )
    base_url = _canonical_base_url(config.get("base_url"))
    output_root = _under_archive(path.parent, "screen config root")
    if config.get("output_root") not in (None, str(output_root)):
        raise PrepareError(f"screen config output_root must be its containing root: {path}")
    for marker in ("RUN_STATUS.json", "SUMMARY.json", "GLOBAL_STARTED_UNIX", "GLOBAL_ENDED_UNIX"):
        if (output_root / marker).exists():
            raise PrepareError(f"screen config already has run marker {marker}: {output_root}")
    return {
        "seed": expected_seed,
        "path": str(path),
        "config_sha256": sha256_file(path),
        "output_root": str(output_root),
        "base_url": base_url,
        "model": config["model"],
        "panel_sha256": config["panel_sha256"],
        "task_count": config["task_count"],
        "query_count": config["query_count"],
        "runner_sha256": runner_sha,
        "query_outputs_read": config["query_outputs_read"],
        "solver_code_executed": config["solver_code_executed"],
    }


def _target_server_argv(source_stage: Mapping[str, Any], model_port: int) -> list[str]:
    argv = source_stage.get("expected_server_argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise PrepareError("source stage has no explicit expected server argv")
    result = list(argv)
    positions = [i for i, value in enumerate(result) if value == "--port"]
    if len(positions) != 1 or positions[0] + 1 >= len(result):
        raise PrepareError("source server argv must have exactly one --port")
    if result[positions[0] + 1] != "8006":
        raise PrepareError("source qwen38 server must use its frozen 8006 source port")
    result[positions[0] + 1] = str(model_port)
    return result


def build_plan(
    *,
    config_paths: list[Path],
    output_root: Path,
    predecessor: str,
    source_plan_path: Path = DEFAULT_SOURCE_PLAN,
    runner_path: Path = DEFAULT_RUNNER,
    screen_python: str = "/usr/bin/python3",
    model_port: int = MODEL_PORT,
    remote_host: str = REMOTE_HOST,
    remote_key: str = REMOTE_KEY,
) -> dict[str, Any]:
    if len(config_paths) != 2:
        raise PrepareError("exactly two screen configs are required")
    if model_port != MODEL_PORT:
        raise PrepareError(f"the reserved screen model port is {MODEL_PORT}")
    if not predecessor or not Path(predecessor).is_absolute():
        raise PrepareError("predecessor must be an absolute path visible to the dispatcher")
    if remote_host != REMOTE_HOST or remote_key != REMOTE_KEY:
        raise PrepareError("the frozen GH200 target must use ubuntu@192.222.56.189 and /home/jcole75/.ssh/tpu_key")
    runner_path = _regular(runner_path, "shadow screen runner")
    configs = [_load_screen_config(path, seed, runner_path) for path, seed in zip(config_paths, SEEDS)]
    if len({item["path"] for item in configs}) != 2 or len({item["output_root"] for item in configs}) != 2:
        raise PrepareError("screen configs and output roots must be distinct")
    if any(item["panel_sha256"] != PANEL_SHA for item in configs):
        raise PrepareError("screen configs do not share the fixed panel")
    source_plan_path = _regular(source_plan_path, "qwen38 source plan")
    source_plan = read_json(source_plan_path, "qwen38 source plan")
    if not isinstance(source_plan, Mapping):
        raise PrepareError("qwen38 source plan must be an object")
    stages = source_plan.get("stages")
    if not isinstance(stages, Mapping) or not isinstance(stages.get("teacher27"), Mapping):
        raise PrepareError("qwen38 source plan has no teacher27 stage")
    source_stage = dict(stages["teacher27"])
    if source_stage.get("model_id") != MODEL_ID or source_stage.get("expected_image_id") != EXPECTED_IMAGE:
        raise PrepareError("qwen38 source plan is not the frozen NVFP4 teacher")
    target_argv = _target_server_argv(source_stage, model_port)
    output_root = _under_archive(output_root, "queue output root")
    if output_root.exists():
        raise PrepareError(f"refusing to overwrite queue output root: {output_root}")
    if not Path(screen_python).is_file():
        raise PrepareError(f"screen Python does not exist: {screen_python}")
    server = {
        "source_container": source_stage["source_container"],
        "expected_image_id": source_stage["expected_image_id"],
        "expected_mounts_sha256": source_stage.get("expected_mounts_sha256"),
        "model_id": MODEL_ID,
        "model_family": source_stage.get("model_family", "Qwen3.8-27B NVFP4"),
        "container_name": "arc-shadow-screen-qwen38-v3-20260909",
        "model_port": model_port,
        "max_model_len": source_stage["max_model_len"],
        "max_num_seqs": source_stage["max_num_seqs"],
        "max_num_batched_tokens": source_stage["max_num_batched_tokens"],
        "kv_cache_memory_bytes": source_stage["kv_cache_memory_bytes"],
        "language_model_only": source_stage["language_model_only"],
        "speculative_method": source_stage["speculative_method"],
        "speculative_tokens": source_stage["speculative_tokens"],
        "expected_server_argv": target_argv,
        # ``target_argv`` already contains the full vllm/serve argv copied
        # from the frozen source plan; do not prepend those entries twice.
        "expected_server_argv_sha256": canonical_sha(target_argv),
        "source_plan_stage": "teacher27",
    }
    run_id = "opencode_task_triage_development15_20260909_shadow_screen_v3"
    return {
        "schema": SCHEMA,
        "status": "prepared",
        "run_id": run_id,
        "output": str(output_root),
        "predecessor": {
            "path": predecessor,
            "summary_path": predecessor.rstrip("/") + "/COMPLETED",
            "terminal_marker": "TERMINAL",
            "success_marker": "COMPLETED",
            "failure_policy": "require_success",
        },
        "screen_configs": configs,
        "screen_config_count": 2,
        "runner": {"path": str(runner_path), "sha256": sha256_file(runner_path)},
        "screen_python": str(Path(screen_python).resolve()),
        "remote": {
            "host": remote_host,
            "ssh_key": remote_key,
            "model_port": model_port,
            "tunnel_local_port": model_port,
            "checks_and_docker_remote": True,
        },
        "model": MODEL_ID,
        "hardware": "GH200",
        "concurrency": CONCURRENCY,
        "model_port": model_port,
        "server": server,
        "source_plan": {"path": str(source_plan_path), "sha256": sha256_file(source_plan_path)},
        "panel_sha256": PANEL_SHA,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "solver_code_executed": False,
        "official_score_claimed": False,
        "lifecycle_contract": {
            "wait_for_predecessor_terminal_then_completed": True,
            "wait_for_empty_gpu_after_predecessor": True,
            "shared_server_for_exactly_two_seeds": True,
            "owned_container_cleanup_only": True,
            "server_bind_mounts_read_only": True,
            "screen_runs_sequentially": True,
        },
        "prepared_unix": time.time(),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True, help="one of exactly two v3 CONFIG.json paths")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--predecessor", required=True)
    parser.add_argument("--source-plan", default=str(DEFAULT_SOURCE_PLAN))
    parser.add_argument("--runner", default=str(DEFAULT_RUNNER))
    parser.add_argument("--screen-python", default="/usr/bin/python3")
    args = parser.parse_args(argv)
    plan = build_plan(
        config_paths=[Path(value) for value in args.config],
        output_root=Path(args.output_root),
        predecessor=args.predecessor,
        source_plan_path=Path(args.source_plan),
        runner_path=Path(args.runner),
        screen_python=args.screen_python,
    )
    output = Path(plan["output"])
    output.mkdir(parents=True)
    _write_json(output / "PLAN.json", plan)
    _write_json(output / "PREPARED.json", {
        "schema": "arc2-shadow-screen-queue-prepared-v1",
        "status": "prepared_not_dispatched",
        "plan_sha256": sha256_file(output / "PLAN.json"),
        "screen_config_count": 2,
        "gpu_action": False,
        "remote_action": False,
        "query_labels_deployed": False,
    })
    print(json.dumps({"status": "prepared", "plan": str(output / "PLAN.json"),
                      "plan_sha256": sha256_file(output / "PLAN.json")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
