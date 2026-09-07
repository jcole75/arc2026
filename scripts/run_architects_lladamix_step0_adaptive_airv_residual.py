#!/usr/bin/env python3
"""Generate a label-safe adaptive AIRV source for frozen NVARC residual slots."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from scripts.run_architects_llada_ttt_curve import (  # noqa: E402
    challenge_only,
    inference_for_task,
    initial_adapter_identity,
    scoped_task_seed,
)

from src.modules.architects_llada_runner import _load_model  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_versions() -> dict[str, str]:
    import torch

    return {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "peft": importlib.metadata.version("peft"),
        "bitsandbytes": importlib.metadata.version("bitsandbytes"),
        "safetensors": importlib.metadata.version("safetensors"),
        "accelerate": importlib.metadata.version("accelerate"),
    }


def validate_prediction(prediction: Any, metrics: dict[str, Any], expected_requests: int) -> bool:
    if not isinstance(prediction, list) or len(prediction) != 1:
        return False
    row = prediction[0]
    if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
        return False
    if not is_grid(row["attempt_1"]) or not is_grid(row["attempt_2"]):
        return False
    queries = metrics.get("queries") or []
    if len(queries) != 1:
        return False
    query = queries[0]
    return int(query.get("decoded_requests") or 0) == expected_requests


def top2_locked(metrics: dict[str, Any], expected_requests: int) -> bool:
    """Stop when every decoded vote lies in at most two valid candidates."""
    queries = metrics.get("queries") or []
    if len(queries) != 1:
        return False
    query = queries[0]
    votes = [int(value) for value in query.get("votes") or []]
    return (
        int(query.get("decoded_requests") or 0) == expected_requests
        and 1 <= int(query.get("unique_candidates") or 0) <= 2
        and sum(votes) == expected_requests
    )


def model_hashes(model: Path, wrapper: Path) -> dict[str, str]:
    return {
        "model_safetensors_sha256": sha256(model / "model.safetensors"),
        "config_json_sha256": sha256(model / "config.json"),
        "wrapper_modeling_sha256": sha256(wrapper / "modeling_recursive.py"),
        "wrapper_configuration_sha256": sha256(wrapper / "configuration_recursive.py"),
    }


def main() -> int:  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("generator must not accept solutions")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory {args.output_dir}")

    plan = load(args.plan)
    if sha256(Path(__file__).resolve()) != plan["runtime"]["runner_sha256"]:
        raise SystemExit("runner hash drift")
    if sha256(args.challenges) != plan["panel"]["challenges_sha256"]:
        raise SystemExit("challenge identity drift")
    if args.model.resolve() != Path(plan["model"]["path"]).resolve():
        raise SystemExit("model path drift")
    if args.initial_adapter.resolve() != Path(plan["initial_adapter"]["path"]).resolve():
        raise SystemExit("initial adapter path drift")
    actual_runtime = runtime_versions()
    if actual_runtime != plan["runtime"]["package_versions"]:
        raise SystemExit(f"runtime version drift: {actual_runtime}")
    wrapper = Path(plan["model"]["wrapper_source"])
    for key, actual in model_hashes(args.model, wrapper).items():
        if actual != plan["model"][key]:
            raise SystemExit(f"model identity drift: {key}")
    adapter = initial_adapter_identity(args.initial_adapter)
    for key in ("adapter_model_sha256", "adapter_config_sha256", "checkpoint_receipt_sha256"):
        if adapter.get(key) != plan["initial_adapter"][key]:
            raise SystemExit(f"initial adapter identity drift: {key}")
    source_audit = Path(plan["initial_adapter"]["source_audit_path"])
    if sha256(source_audit) != plan["initial_adapter"]["source_audit_sha256"]:
        raise SystemExit("initial adapter source-audit drift")
    source_audit_payload = load(source_audit)
    if (
        source_audit_payload.get("decision") != "REJECT_LONGER_GLOBAL_QLORA_AT_LR2E5"
        or source_audit_payload.get("selected_checkpoint") != 0
        or source_audit_payload.get("promotion_approved") is not False
    ):
        raise SystemExit("initial adapter was not selected by the terminal rejected curve")

    challenges = load(args.challenges)
    residual_slots = {
        str(task_id): [int(value) for value in indices] for task_id, indices in plan["panel"]["residual_slots"].items()
    }
    task_order = [str(value) for value in plan["panel"]["task_ids"]]
    if set(task_order) != set(residual_slots):
        raise SystemExit("task/residual map mismatch")
    tasks = {task_id: challenge_only(challenges[task_id], task_id) for task_id in task_order}
    query_keys: list[str] = []
    for task_id in task_order:
        indices = residual_slots[task_id]
        if len(set(indices)) != len(indices):
            raise SystemExit(f"duplicate residual index for {task_id}")
        for index in indices:
            if index < 0 or index >= len(tasks[task_id]["test"]):
                raise SystemExit(f"residual index out of range: {task_id}/{index}")
            query_keys.append(f"{task_id}_{index}")
    if len(query_keys) != int(plan["panel"]["query_count"]):
        raise SystemExit("query count mismatch")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output / "protocol.json",
        {
            "protocol": plan["protocol"],
            "plan_sha256": sha256(args.plan),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "challenges_sha256": sha256(args.challenges),
            "query_labels_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "solutions_argument_supported": False,
            "task_ids": task_order,
            "query_keys": query_keys,
            "initial_adapter": adapter,
            "runtime_versions": actual_runtime,
        },
    )

    from peft import PeftModel
    import torch

    started = time.time()
    model_started = time.time()
    loaded = _load_model(
        str(args.model),
        {
            "architects_llada_dtype": plan["model"]["dtype"],
            "architects_llada_device_map": plan["model"]["device_map"],
            "architects_llada_disable_flash_attention": plan["model"]["disable_flash_attention"],
            "architects_llada_recursive_wrapper_source": str(wrapper),
        },
        {"architects_llada_recursions": int(plan["adaptive"]["high"]["recursions"])},
    )
    loaded.model.mlm = PeftModel.from_pretrained(
        loaded.model.mlm,
        args.initial_adapter,
        is_trainable=False,
        local_files_only=True,
    )
    loaded.model.eval()
    model_load_seconds = time.time() - model_started
    low_predictions: dict[str, Any] = {}
    high_predictions: dict[str, Any] = {}
    low_metrics: dict[str, Any] = {}
    high_metrics: dict[str, Any] = {}
    route: dict[str, Any] = {}
    try:
        low = plan["adaptive"]["low"]
        high = plan["adaptive"]["high"]
        for offset, key in enumerate(query_keys):
            task_id, index_text = key.rsplit("_", 1)
            index = int(index_text)
            projected = {
                "train": copy.deepcopy(tasks[task_id]["train"]),
                "test": [copy.deepcopy(tasks[task_id]["test"][index])],
            }
            seed = scoped_task_seed(
                int(plan["adaptive"]["seed"]), key, offset, scope="task_id_sha256_v1", namespace="low"
            )
            predicted, metrics = inference_for_task(
                loaded,
                projected,
                key,
                recursions=int(low["recursions"]),
                augmentations=int(low["augmentations"]),
                batch_size=int(low["batch_size"]),
                seed=seed,
            )
            low_predictions[key] = predicted[0]
            low_metrics[key] = metrics
            locked = validate_prediction(predicted, metrics, int(low["augmentations"])) and top2_locked(
                metrics, int(low["augmentations"])
            )
            route[key] = {"low_seed": seed, "low_top2_locked": locked, "selected_stage": "low" if locked else "high"}
            atomic_json(output / "low_predictions.json", low_predictions)
            atomic_json(output / "low_metrics.json", low_metrics)
            atomic_json(output / "route.json", route)
            print(f"low key={key} top2_locked={locked}", flush=True)

        for offset, key in enumerate(query_keys):
            if route[key]["selected_stage"] != "high":
                continue
            task_id, index_text = key.rsplit("_", 1)
            index = int(index_text)
            projected = {
                "train": copy.deepcopy(tasks[task_id]["train"]),
                "test": [copy.deepcopy(tasks[task_id]["test"][index])],
            }
            seed = scoped_task_seed(
                int(plan["adaptive"]["seed"]), key, offset, scope="task_id_sha256_v1", namespace="high"
            )
            predicted, metrics = inference_for_task(
                loaded,
                projected,
                key,
                recursions=int(high["recursions"]),
                augmentations=int(high["augmentations"]),
                batch_size=int(high["batch_size"]),
                seed=seed,
            )
            if not validate_prediction(predicted, metrics, int(high["augmentations"])):
                raise RuntimeError(f"incomplete high-stage prediction: {key}")
            high_predictions[key] = predicted[0]
            high_metrics[key] = metrics
            route[key]["high_seed"] = seed
            atomic_json(output / "high_predictions.json", high_predictions)
            atomic_json(output / "high_metrics.json", high_metrics)
            atomic_json(output / "route.json", route)
            print(f"high key={key} complete", flush=True)

        final_predictions = {
            key: (high_predictions[key] if route[key]["selected_stage"] == "high" else low_predictions[key])
            for key in query_keys
        }
        if any(
            not is_grid(row[attempt]) for row in final_predictions.values() for attempt in ("attempt_1", "attempt_2")
        ):
            raise RuntimeError("invalid final candidate grid")
        run = {
            "status": "complete",
            "query_labels_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "task_ids": task_order,
            "query_keys": query_keys,
            "model_load_seconds": model_load_seconds,
            "wall_seconds": time.time() - started,
            "low_queries": len(low_predictions),
            "high_queries": len(high_predictions),
            "route_counts": {
                "low": sum(value["selected_stage"] == "low" for value in route.values()),
                "high": sum(value["selected_stage"] == "high" for value in route.values()),
            },
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        atomic_json(output / "final_predictions.json", final_predictions)
        atomic_json(output / "run.json", run)
        (output / "COMPLETE").write_text(sha256(output / "run.json") + "\n", encoding="utf-8")
    finally:
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
