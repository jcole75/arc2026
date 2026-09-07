#!/usr/bin/env python3
"""Label-safe original-style per-task LLaDA LoRA TTT curve."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from src.modules.architects_llada_runner import (  # noqa: E402
    _candidate_transforms,
    _encode_prompt,
    _fmt_array,
    _generate_many,
    _GenerationRequest,
    _load_model,
    _shape_from_task,
)
from src.modules.grid_utils import is_grid  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def initial_adapter_identity(path: Path) -> dict[str, Any]:
    adapter_model = path / "adapter_model.safetensors"
    adapter_config = path / "adapter_config.json"
    if not adapter_model.is_file() or not adapter_config.is_file():
        raise ValueError("initial adapter requires adapter_model.safetensors and adapter_config.json")
    identity: dict[str, Any] = {
        "path": str(path.resolve()),
        "adapter_model_sha256": sha256(adapter_model),
        "adapter_config_sha256": sha256(adapter_config),
    }
    checkpoint_receipt = path / "checkpoint_receipt.json"
    if checkpoint_receipt.is_file():
        identity["checkpoint_receipt_sha256"] = sha256(checkpoint_receipt)
    return identity


def require_planned_initial_adapter(
    plan: dict[str, Any],
    path: Path | None,
) -> dict[str, Any] | None:
    planned = plan.get("initial_adapter")
    if path is None:
        if planned is not None:
            raise ValueError("plan requires an initial adapter but none was supplied")
        return None
    if not isinstance(planned, dict):
        raise ValueError("unplanned initial adapter supplied")
    actual = initial_adapter_identity(path)
    for key in (
        "path",
        "adapter_model_sha256",
        "adapter_config_sha256",
        "checkpoint_receipt_sha256",
    ):
        if key in planned and actual.get(key) != planned[key]:
            raise ValueError(f"initial adapter identity drift for {key}")
    return actual


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def challenge_only(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    train = []
    for row in task.get("train") or []:
        if not is_grid(row.get("input")) or not is_grid(row.get("output")):
            raise ValueError(f"invalid train pair in {task_id}")
        train.append({"input": row["input"], "output": row["output"]})
    tests = []
    for index, row in enumerate(task.get("test") or []):
        if set(row) != {"input"} or not is_grid(row.get("input")):
            raise ValueError(f"test-label or invalid input in {task_id}/{index}")
        tests.append({"input": row["input"]})
    if len(train) < 2 or not tests:
        raise ValueError(f"TTT requires at least two train pairs and one query: {task_id}")
    return {"train": train, "test": tests}


def all_query_candidates_agree(predicted: Any) -> bool:
    """Return true only for a complete set of two identical valid ARC grids."""
    if not isinstance(predicted, list) or not predicted:
        return False
    for row in predicted:
        if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
            return False
        if not is_grid(row["attempt_1"]) or not is_grid(row["attempt_2"]):
            return False
        if row["attempt_1"] != row["attempt_2"]:
            return False
    return True


def random_transform(seed: int) -> list[str]:
    rng = random.Random(seed)
    geom = [
        [],
        ["tp"],
        ["rt"],
        ["rt", "rt"],
        ["rt", "rt", "rt"],
        ["tp", "rt"],
        ["tp", "rt", "rt"],
        ["tp", "rt", "rt", "rt"],
    ]
    transform = list(rng.choice(geom))
    permutation = list(range(10))
    rng.shuffle(permutation)
    transform.append("perm" + "".join(str(value) for value in permutation))
    return transform


def scoped_task_seed(
    base_seed: int,
    task_id: str,
    task_offset: int,
    *,
    scope: str,
    namespace: str,
    step: int = 0,
) -> int:
    """Derive a reproducible seed without coupling task output to panel order."""
    if scope == "panel_offset_v1":
        multiplier = 1000 if namespace == "inference" else 100000
        return base_seed + task_offset * multiplier + step
    if scope == "global_fixed_v1":
        return base_seed + step
    if scope == "task_id_sha256_v1":
        payload = f"{scope}:{base_seed}:{namespace}:{task_id}:{step}".encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)
    raise ValueError(f"unsupported task seed scope: {scope}")


def training_prompt(
    task: dict[str, Any],
    transforms: list[str],
    seed: int,
    training_pairs_per_step: int | None,
) -> tuple[str, int]:
    rows = copy.deepcopy(task["train"])
    random.Random(seed).shuffle(rows)
    if training_pairs_per_step is not None:
        if training_pairs_per_step < 2 or training_pairs_per_step > len(rows):
            raise ValueError("training_pairs_per_step must be between two and the task train count")
        rows = rows[:training_pairs_per_step]
    parts: list[str] = []
    for row in rows:
        parts.extend(
            [
                "I",
                _fmt_array(row["input"], transforms=transforms),
                "O",
                _fmt_array(row["output"], transforms=transforms),
            ]
        )
    return "".join(parts), len(rows)


def masked_training_batch(
    loaded: Any,
    task: dict[str, Any],
    seed: int,
    training_pairs_per_step: int | None,
) -> tuple[dict[str, Any], int]:
    import torch

    prompt, pair_count = training_prompt(
        task,
        random_transform(seed),
        seed,
        training_pairs_per_step,
    )
    encoded = _encode_prompt(loaded, prompt)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    position_ids = encoded["position_ids"]
    i_token = int(loaded.tokenizer.get_vocab()["I"])
    o_token = int(loaded.tokenizer.get_vocab()["O"])
    begins = (input_ids == o_token).nonzero(as_tuple=False).flatten() + 1
    next_inputs = (input_ids == i_token).nonzero(as_tuple=False).flatten()
    if len(begins) != pair_count or len(next_inputs) != pair_count:
        raise ValueError("training prompt delimiter count drift")
    ends = torch.empty_like(begins)
    ends[:-1] = next_inputs[1:]
    ends[-1] = input_ids.numel()
    if not bool((begins < ends).all()):
        raise ValueError("empty output segment in TTT prompt")

    rng = random.Random(seed)
    mask_count = rng.randint(1, max(1, len(begins) - 1))
    selected = rng.sample(range(len(begins)), mask_count)
    labels = input_ids.clone()
    masked = torch.zeros_like(input_ids, dtype=torch.bool)
    loss_weight = torch.zeros_like(input_ids, dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    for index in selected:
        begin = int(begins[index])
        end = int(ends[index])
        draws = torch.rand(end - begin, generator=generator)
        probability = rng.random()
        active = draws <= max(float(draws.min()), probability)
        masked[begin:end] = active
        active_count = int(active.sum())
        loss_weight[begin:end][active] = 1.0 / max(20, active_count)
    if not bool(masked.any()):
        raise ValueError("TTT produced no masked tokens")
    corrupted = input_ids.clone()
    corrupted[masked] = loaded.mask_token_id
    device = loaded.device
    return (
        {
            "input_ids": corrupted.unsqueeze(0).to(device),
            "attention_mask": attention_mask.unsqueeze(0).to(device),
            "position_ids": position_ids.unsqueeze(0).to(device),
            "labels": labels.unsqueeze(0).to(device),
            "masked": masked.unsqueeze(0).to(device),
            "loss_weight": loss_weight.unsqueeze(0).to(device),
        },
        int(masked.sum()),
    )


def inference_for_task(
    loaded: Any,
    task: dict[str, Any],
    task_id: str,
    *,
    recursions: int,
    augmentations: int,
    batch_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    submissions: list[dict[str, Any]] = []
    query_metrics = []
    for query_index, test_row in enumerate(task["test"]):
        projected = {"train": task["train"], "test": [test_row]}
        output_shape = _shape_from_task(projected, allow_constant_output=True, fallback="input")
        if output_shape is None:
            raise ValueError(f"no symbolic output shape for {task_id}/{query_index}")
        transforms = _candidate_transforms(augmentations, seed=seed + query_index)
        requests = [
            _GenerationRequest(
                task_key=f"{task_id}_{query_index}",
                task=projected,
                shape=output_shape,
                transforms=transform,
            )
            for transform in transforms
        ]
        counter: Counter[tuple[tuple[int, ...], ...]] = Counter()
        batches = []
        for start in range(0, len(requests), batch_size):
            chunk = requests[start : start + batch_size]
            grids, metrics = _generate_many(loaded, chunk, recursions=recursions)
            metrics["query_index"] = query_index
            batches.append(metrics)
            for grid in grids:
                if grid is not None:
                    counter[tuple(tuple(int(cell) for cell in row) for row in grid)] += 1
        candidates = [[[int(cell) for cell in row] for row in grid] for grid, _ in counter.most_common(2)]
        while len(candidates) < 2:
            candidates.append(candidates[0] if candidates else [[0]])
        submissions.append({"attempt_1": candidates[0], "attempt_2": candidates[1]})
        query_metrics.append(
            {
                "query_index": query_index,
                "shape": list(output_shape),
                "decoded_requests": sum(counter.values()),
                "unique_candidates": len(counter),
                "votes": [count for _, count in counter.most_common(2)],
                "batches": batches,
            }
        )
    return submissions, {"task_id": task_id, "queries": query_metrics}


def main() -> int:  # noqa: PLR0912,PLR0915 - fail-closed experiment orchestration is explicit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--initial-adapter",
        type=Path,
        help="Optional persistent corpus-trained LoRA used as the per-task TTT starting point.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("TTT runner must not accept solutions")

    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
        set_peft_model_state_dict,
    )
    import torch
    import torch.nn.functional as functional
    from transformers import get_cosine_schedule_with_warmup

    plan = load(args.plan)
    model_settings = plan["model"]
    runtime_versions = {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "peft": importlib.metadata.version("peft"),
        "bitsandbytes": importlib.metadata.version("bitsandbytes"),
        "safetensors": importlib.metadata.version("safetensors"),
        "accelerate": importlib.metadata.version("accelerate"),
    }
    expected_runtime = {str(key): str(value) for key, value in plan["runtime"]["package_versions"].items()}
    if runtime_versions != expected_runtime:
        raise SystemExit(f"runtime version drift: expected={expected_runtime} actual={runtime_versions}")
    if plan["runtime"].get("runner_sha256") != sha256(Path(__file__).resolve()):
        raise SystemExit("runner hash drift")
    llada_runner_path = ROOT / "src/modules/architects_llada_runner.py"
    expected_llada_runner = plan["runtime"].get("llada_runner_sha256")
    if expected_llada_runner and expected_llada_runner != sha256(llada_runner_path):
        raise SystemExit("LLaDA inference runner hash drift")
    if args.model.resolve() != Path(model_settings["path"]).resolve():
        raise SystemExit("model path does not match plan")
    model_hashes = {
        "model_safetensors_sha256": sha256(args.model / "model.safetensors"),
        "config_json_sha256": sha256(args.model / "config.json"),
    }
    wrapper_source = str(model_settings.get("wrapper_source") or "")
    if wrapper_source:
        model_hashes.update(
            {
                "wrapper_modeling_sha256": sha256(Path(wrapper_source) / "modeling_recursive.py"),
                "wrapper_configuration_sha256": sha256(Path(wrapper_source) / "configuration_recursive.py"),
            }
        )
    for key, actual in model_hashes.items():
        if actual != model_settings[key]:
            raise SystemExit(f"model identity drift for {key}")
    challenges = load(args.challenges)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    tasks = {task_id: challenge_only(challenges[task_id], task_id) for task_id in task_ids}
    ttt = plan["ttt"]
    inference = plan["inference"]
    early_stop_on_zero_shot_agreement = bool(ttt.get("early_stop_on_zero_shot_agreement", False))
    seed_scope = str(inference.get("seed_scope", "panel_offset_v1"))
    if seed_scope not in {"panel_offset_v1", "task_id_sha256_v1", "global_fixed_v1"}:
        raise SystemExit(f"unsupported inference seed scope: {seed_scope}")
    checkpoints = sorted({int(value) for value in ttt["evaluation_checkpoints"]})
    total_steps = int(ttt["steps"])
    if not checkpoints or checkpoints[0] != 0 or checkpoints[-1] != total_steps:
        raise SystemExit("TTT checkpoints must include zero and the final step")

    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        initial_adapter_receipt = require_planned_initial_adapter(plan, args.initial_adapter)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    atomic_json(
        output_dir / "protocol.json",
        {
            "protocol": plan["protocol"],
            "plan_sha256": sha256(args.plan),
            "challenges_sha256": sha256(args.challenges),
            "task_ids": task_ids,
            "query_count": sum(len(task["test"]) for task in tasks.values()),
            "solution_file_argument_supported": False,
            "test_outputs_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "initial_adapter": initial_adapter_receipt,
            "runtime_versions": runtime_versions,
            "model_hashes": model_hashes,
            "seed_scope": seed_scope,
            "early_stop_on_zero_shot_agreement": early_stop_on_zero_shot_agreement,
        },
    )

    started = time.time()
    torch.manual_seed(int(ttt["seed"]))
    loaded = _load_model(
        str(args.model),
        {
            "architects_llada_dtype": model_settings.get("dtype", "bf16"),
            "architects_llada_device_map": model_settings.get("device_map", "single_cuda"),
            "architects_llada_disable_flash_attention": bool(model_settings.get("disable_flash_attention", False)),
            "architects_llada_recursive_wrapper_source": wrapper_source,
        },
        {"architects_llada_recursions": int(inference["recursions"])},
    )
    base = loaded.model.mlm
    if getattr(base.config, "quantization_config", None) is not None:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        loaded.model.mlm = base
    activation_checkpointing = ttt.get("activation_checkpointing")
    if activation_checkpointing:
        modeling_module = sys.modules[type(base.model).__module__]
        strategy = modeling_module.ActivationCheckpointingStrategy(str(activation_checkpointing))
        base.model.set_activation_checkpointing(strategy)
    if args.initial_adapter is None:
        adapter = get_peft_model(
            base,
            LoraConfig(
                target_modules=[str(value) for value in ttt["target_modules"]],
                r=int(ttt["lora_rank"]),
                lora_alpha=int(ttt["lora_alpha"]),
                lora_dropout=float(ttt["lora_dropout"]),
                bias="none",
                use_rslora=bool(ttt["use_rslora"]),
            ),
        )
    else:
        adapter = PeftModel.from_pretrained(
            base,
            args.initial_adapter,
            is_trainable=True,
            local_files_only=True,
        )
    loaded.model.mlm = adapter
    initial_adapter = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(adapter).items()}
    trainable = sum(parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in adapter.parameters())
    submissions = {str(step): {} for step in checkpoints}
    task_reports = []
    run_peak_allocated = 0
    run_peak_reserved = 0

    for task_offset, task_id in enumerate(task_ids):
        task_started = time.time()
        inference_seed = scoped_task_seed(
            int(ttt["seed"]),
            task_id,
            task_offset,
            scope=seed_scope,
            namespace="inference",
        )
        set_result = set_peft_model_state_dict(adapter, initial_adapter, adapter_name="default")
        if getattr(set_result, "unexpected_keys", None):
            raise RuntimeError(f"adapter reset failed: {set_result.unexpected_keys}")
        parameters = [(name, parameter) for name, parameter in adapter.named_parameters() if parameter.requires_grad]
        normal = [parameter for name, parameter in parameters if "wte" not in name and "ff_out" not in name]
        embedding = [parameter for name, parameter in parameters if "wte" in name or "ff_out" in name]
        optimizer = torch.optim.AdamW(
            [
                {"params": normal, "lr": float(ttt["learning_rate"])},
                {"params": embedding, "lr": float(ttt["embedding_learning_rate"])},
            ],
            betas=tuple(float(value) for value in ttt["betas"]),
            weight_decay=float(ttt["weight_decay"]),
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(ttt["warmup_steps"]),
            num_training_steps=total_steps,
            num_cycles=float(ttt["cosine_cycles"]),
        )
        training_rows = []
        checkpoint_metrics = []
        task_peak_allocated = 0
        task_peak_reserved = 0
        training_peak_allocated = 0
        training_peak_reserved = 0
        early_stopped = False

        for step in range(total_steps + 1):
            if step in checkpoints:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if activation_checkpointing:
                    base.model.set_activation_checkpointing(None)
                loaded.model.eval()
                checkpoint_started = time.time()
                predicted, infer_metrics = inference_for_task(
                    loaded,
                    tasks[task_id],
                    task_id,
                    recursions=int(inference["recursions"]),
                    augmentations=int(inference["infer_augs"]),
                    batch_size=int(inference["batch_size"]),
                    seed=inference_seed,
                )
                torch.cuda.synchronize()
                checkpoint_wall_seconds = time.time() - checkpoint_started
                submissions[str(step)][task_id] = predicted
                checkpoint_metrics.append(
                    {
                        "step": step,
                        "seed": inference_seed,
                        "inference": infer_metrics,
                        "wall_seconds": checkpoint_wall_seconds,
                        "task_elapsed_seconds": time.time() - task_started,
                    }
                )
                for query in infer_metrics["queries"]:
                    for batch_metrics in query["batches"]:
                        task_peak_allocated = max(
                            task_peak_allocated,
                            int(batch_metrics["cuda_peak_allocated_bytes"]),
                        )
                        task_peak_reserved = max(
                            task_peak_reserved,
                            int(batch_metrics["cuda_peak_reserved_bytes"]),
                        )
                atomic_json(output_dir / f"submission_step_{step}.json", submissions[str(step)])
                atomic_json(output_dir / "progress.json", {"task_id": task_id, "step": step})
                print(f"task={task_id} checkpoint={step} inference_complete", flush=True)
                if (
                    step == 0
                    and total_steps > 0
                    and early_stop_on_zero_shot_agreement
                    and all_query_candidates_agree(predicted)
                ):
                    for later_step in checkpoints:
                        if later_step == 0:
                            continue
                        submissions[str(later_step)][task_id] = copy.deepcopy(predicted)
                        checkpoint_metrics.append(
                            {
                                "step": later_step,
                                "seed": inference_seed,
                                "inference": copy.deepcopy(infer_metrics),
                                "wall_seconds": 0.0,
                                "task_elapsed_seconds": time.time() - task_started,
                                "reused_from_step": 0,
                                "reason": "all_query_candidates_agree",
                            }
                        )
                        atomic_json(
                            output_dir / f"submission_step_{later_step}.json",
                            submissions[str(later_step)],
                        )
                    atomic_json(
                        output_dir / "progress.json",
                        {
                            "task_id": task_id,
                            "step": max(checkpoints),
                            "early_stopped": True,
                            "reason": "all_query_candidates_agree",
                        },
                    )
                    print(
                        f"task={task_id} early_stop=all_query_candidates_agree",
                        flush=True,
                    )
                    early_stopped = True
                    break
            if step == total_steps:
                break

            if activation_checkpointing:
                base.model.set_activation_checkpointing(strategy)
            loaded.model.train()
            training_step_started = time.time()
            seed = scoped_task_seed(
                int(ttt["seed"]),
                task_id,
                task_offset,
                scope=seed_scope,
                namespace="training",
                step=step,
            )
            torch.cuda.reset_peak_memory_stats()
            batch, masked_tokens = masked_training_batch(
                loaded,
                tasks[task_id],
                seed,
                int(ttt["training_pairs_per_step"]) if ttt.get("training_pairs_per_step") is not None else None,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = adapter(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    return_dict=True,
                )
                masked = batch["masked"]
                token_loss = functional.cross_entropy(outputs.logits[masked], batch["labels"][masked], reduction="none")
                loss = (token_loss * batch["loss_weight"][masked]).sum()
            loss.backward()
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            step_peak_allocated = int(torch.cuda.max_memory_allocated())
            step_peak_reserved = int(torch.cuda.max_memory_reserved())
            training_peak_allocated = max(training_peak_allocated, step_peak_allocated)
            training_peak_reserved = max(training_peak_reserved, step_peak_reserved)
            task_peak_allocated = max(task_peak_allocated, step_peak_allocated)
            task_peak_reserved = max(task_peak_reserved, step_peak_reserved)
            with torch.no_grad():
                accuracy = float((outputs.logits[masked].argmax(-1) == batch["labels"][masked]).float().mean())
            training_rows.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "masked_tokens": masked_tokens,
                    "masked_token_accuracy": accuracy,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "cuda_peak_allocated_bytes": step_peak_allocated,
                    "cuda_peak_reserved_bytes": step_peak_reserved,
                    "wall_seconds": time.time() - training_step_started,
                }
            )
            if step == 0 or (step + 1) % 4 == 0:
                print(
                    f"task={task_id} train_step={step + 1}/{total_steps} "
                    f"loss={float(loss.detach()):.6f} masked={masked_tokens} accuracy={accuracy:.4f}",
                    flush=True,
                )
            optimizer.zero_grad(set_to_none=True)
            del outputs, token_loss, loss, batch, masked

        run_peak_allocated = max(run_peak_allocated, task_peak_allocated)
        run_peak_reserved = max(run_peak_reserved, task_peak_reserved)
        task_reports.append(
            {
                "task_id": task_id,
                "wall_seconds": time.time() - task_started,
                "training": training_rows,
                "checkpoints": checkpoint_metrics,
                "early_stopped": early_stopped,
                "early_stop_reason": ("all_query_candidates_agree" if early_stopped else None),
                "memory": {
                    "training_peak_allocated_bytes": training_peak_allocated,
                    "training_peak_reserved_bytes": training_peak_reserved,
                    "task_peak_allocated_bytes": task_peak_allocated,
                    "task_peak_reserved_bytes": task_peak_reserved,
                },
            }
        )
        atomic_json(output_dir / "task_reports.json", task_reports)

    for step in checkpoints:
        if sorted(submissions[str(step)]) != sorted(task_ids):
            raise RuntimeError(f"incomplete TTT checkpoint submission: {step}")
    atomic_json(
        output_dir / "run.json",
        {
            "status": "complete",
            "task_ids": task_ids,
            "query_count": sum(len(task["test"]) for task in tasks.values()),
            "ttt_steps": total_steps,
            "checkpoints": checkpoints,
            "trainable_parameters": trainable,
            "base_parameters": total,
            "activation_checkpointing": activation_checkpointing,
            "training_pairs_per_step": ttt.get("training_pairs_per_step"),
            "early_stop_on_zero_shot_agreement": early_stop_on_zero_shot_agreement,
            "early_stopped_task_ids": [row["task_id"] for row in task_reports if row["early_stopped"]],
            "cuda_peak_allocated_bytes": run_peak_allocated,
            "cuda_peak_reserved_bytes": run_peak_reserved,
            "task_reports": task_reports,
            "wall_seconds": time.time() - started,
            "query_labels_used_for_training": False,
            "initial_adapter": initial_adapter_receipt,
        },
    )
    (output_dir / "COMPLETE").write_text(f"{time.time()}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
