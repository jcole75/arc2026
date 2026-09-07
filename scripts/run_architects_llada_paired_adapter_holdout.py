#!/usr/bin/env python3
"""Run matched base and persistent-adapter LLaDA inference without labels."""

from __future__ import annotations

import argparse
import hashlib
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
)

from src.modules.architects_llada_runner import _load_model  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run_arm(
    *,
    loaded: Any,
    tasks: dict[str, dict[str, Any]],
    task_ids: list[str],
    inference: dict[str, Any],
    seed: int,
    arm: str,
    output_dir: Path,
) -> dict[str, Any]:
    import torch

    arm_dir = output_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=False)
    submissions: dict[str, Any] = {}
    reports = []
    started = time.time()
    peak_allocated = 0
    peak_reserved = 0
    for task_offset, task_id in enumerate(task_ids):
        torch.cuda.empty_cache()
        loaded.model.eval()
        predicted, metrics = inference_for_task(
            loaded,
            tasks[task_id],
            task_id,
            recursions=int(inference["recursions"]),
            augmentations=int(inference["infer_augs"]),
            batch_size=int(inference["batch_size"]),
            seed=seed + task_offset * 1000,
        )
        submissions[task_id] = predicted
        reports.append(metrics)
        for query in metrics["queries"]:
            for batch in query["batches"]:
                peak_allocated = max(
                    peak_allocated, int(batch["cuda_peak_allocated_bytes"])
                )
                peak_reserved = max(
                    peak_reserved, int(batch["cuda_peak_reserved_bytes"])
                )
        atomic_json(arm_dir / "submission.json", submissions)
        atomic_json(arm_dir / "task_reports.json", reports)
        atomic_json(
            output_dir / "progress.json",
            {"arm": arm, "task_id": task_id, "completed_tasks": len(reports)},
        )
        print(f"arm={arm} task={task_id} inference_complete", flush=True)
    run = {
        "status": "complete",
        "arm": arm,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(tasks[task_id]["test"]) for task_id in task_ids),
        "wall_seconds": time.time() - started,
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
        "task_reports": reports,
        "query_labels_used_for_training": False,
        "test_outputs_used_for_generation": False,
    }
    atomic_json(arm_dir / "run.json", run)
    (arm_dir / "COMPLETE").write_text(f"{time.time()}\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("generator must not accept solutions")

    from peft import PeftModel
    import torch

    plan = load(args.plan)
    challenges = load(args.challenges)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    tasks = {task_id: challenge_only(challenges[task_id], task_id) for task_id in task_ids}
    query_count = sum(len(task["test"]) for task in tasks.values())
    if query_count != int(plan["panel"]["query_count"]):
        raise SystemExit("query count drift")
    adapter_model = args.adapter / "adapter_model.safetensors"
    adapter_config = args.adapter / "adapter_config.json"
    if not adapter_model.is_file() or not adapter_config.is_file():
        raise SystemExit("persistent adapter is incomplete")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(
        output_dir / "protocol.json",
        {
            "protocol": plan["protocol"],
            "plan_sha256": sha256(args.plan),
            "challenges_sha256": sha256(args.challenges),
            "task_ids": task_ids,
            "query_count": query_count,
            "solution_file_argument_supported": False,
            "test_outputs_used_for_generation": False,
            "test_outputs_used_for_training": False,
            "adapter_model_sha256": sha256(adapter_model),
            "adapter_config_sha256": sha256(adapter_config),
        },
    )

    seed = int(plan["inference"]["seed"])
    torch.manual_seed(seed)
    loaded = _load_model(
        str(args.model),
        {"architects_llada_dtype": "bf16", "architects_llada_device_map": "single_cuda"},
        {},
    )
    base_model = loaded.model.mlm
    started = time.time()
    base_run = run_arm(
        loaded=loaded,
        tasks=tasks,
        task_ids=task_ids,
        inference=plan["inference"],
        seed=seed,
        arm="base",
        output_dir=output_dir,
    )
    adapter_model_loaded = PeftModel.from_pretrained(
        base_model,
        args.adapter,
        is_trainable=False,
        local_files_only=True,
    )
    loaded.model.mlm = adapter_model_loaded
    adapter_run = run_arm(
        loaded=loaded,
        tasks=tasks,
        task_ids=task_ids,
        inference=plan["inference"],
        seed=seed,
        arm="adapter_step16",
        output_dir=output_dir,
    )
    atomic_json(
        output_dir / "run.json",
        {
            "status": "complete",
            "arms": {"base": base_run, "adapter_step16": adapter_run},
            "wall_seconds": time.time() - started,
            "task_ids": task_ids,
            "query_count": query_count,
            "test_outputs_used_for_generation": False,
            "test_outputs_used_for_training": False,
        },
    )
    (output_dir / "COMPLETE").write_text(f"{time.time()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
