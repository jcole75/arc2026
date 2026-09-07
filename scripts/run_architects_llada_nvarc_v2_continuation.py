#!/usr/bin/env python3
"""Continue the recursive ARChitects LLaDA checkpoint on rebuilt NVARC v2."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
# Frozen bundles must win over a possibly older host checkout even when the
# bundle also appears later in PYTHONPATH.  Merely checking membership leaves
# the current working directory ahead of the immutable dependency graph.
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from scripts.run_architects_llada_ttt_curve import (  # noqa: E402
    challenge_only,
    inference_for_task,
    masked_training_batch,
)

from src.modules.architects_llada_runner import _load_model  # noqa: E402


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


def parse_grid(text: str) -> list[list[int]]:
    lines = text.strip().splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError("empty grid text")
    if any(any(char not in "0123456789" for char in line) for line in lines):
        raise ValueError("non-numeric grid text")
    width = len(lines[0])
    if width == 0 or any(len(line) != width for line in lines):
        raise ValueError("non-rectangular grid text")
    if len(lines) > 30 or width > 30:
        raise ValueError("grid exceeds ARC dimensions")
    return [[int(char) for char in line] for line in lines]


def messages_to_task(messages: list[dict[str, Any]]) -> dict[str, Any]:
    if len(messages) < 4 or len(messages) % 2:
        raise ValueError("training row must contain at least two user/assistant pairs")
    pairs = []
    for index in range(0, len(messages), 2):
        user = messages[index]
        assistant = messages[index + 1]
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            raise ValueError("message role alternation drift")
        pairs.append(
            {
                "input": parse_grid(str(user.get("content") or "")),
                "output": parse_grid(str(assistant.get("content") or "")),
            }
        )
    return {"train": pairs, "test": []}


def save_checkpoint(
    *,
    output_dir: Path,
    step: int,
    adapter: Any,
    optimizer: Any,
    scheduler: Any,
    data_state: dict[str, Any],
    save_optimizer: bool,
) -> None:
    import torch

    checkpoint = output_dir / f"checkpoint-{step:06d}"
    if checkpoint.exists():
        raise RuntimeError(f"refusing to overwrite checkpoint {checkpoint}")
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    temporary.mkdir(parents=True)
    adapter.save_pretrained(temporary, safe_serialization=True)
    if save_optimizer:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all(),
                "data_state": data_state,
                "step": step,
            },
            temporary / "training_state.pt",
        )
    atomic_json(
        temporary / "checkpoint_receipt.json",
        {
            "step": step,
            "save_optimizer": save_optimizer,
            "data_state": data_state,
        },
    )
    temporary.replace(checkpoint)


def main() -> int:  # noqa: PLR0912,PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-receipt", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("training runner must not accept solutions")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import pyarrow.parquet as parquet
    import torch
    import torch.nn.functional as functional
    from transformers import get_cosine_schedule_with_warmup

    plan = load(args.plan)
    runtime_versions = {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "peft": importlib.metadata.version("peft"),
        "bitsandbytes": importlib.metadata.version("bitsandbytes"),
        "pyarrow": importlib.metadata.version("pyarrow"),
        "huggingface-hub": importlib.metadata.version("huggingface-hub"),
        "tokenizers": importlib.metadata.version("tokenizers"),
        "safetensors": importlib.metadata.version("safetensors"),
        "accelerate": importlib.metadata.version("accelerate"),
    }
    expected_runtime = {
        str(key): str(value)
        for key, value in plan["runtime"]["package_versions"].items()
    }
    if runtime_versions != expected_runtime:
        raise SystemExit(
            f"runtime version drift: expected={expected_runtime} actual={runtime_versions}"
        )
    if sha256(Path(__file__).resolve()) != plan["runtime"]["runner_sha256"]:
        raise SystemExit("runner hash drift")
    llada_runner_path = ROOT / "src/modules/architects_llada_runner.py"
    if sha256(llada_runner_path) != plan["runtime"]["llada_runner_sha256"]:
        raise SystemExit("LLaDA inference runner hash drift")

    model_settings = plan["model"]
    if args.model.resolve() != Path(model_settings["path"]).resolve():
        raise SystemExit("model path does not match plan")
    model_hashes = {
        "model_safetensors_sha256": sha256(args.model / "model.safetensors"),
        "config_json_sha256": sha256(args.model / "config.json"),
        "wrapper_modeling_sha256": sha256(
            Path(model_settings["wrapper_source"]) / "modeling_recursive.py"
        ),
        "wrapper_configuration_sha256": sha256(
            Path(model_settings["wrapper_source"]) / "configuration_recursive.py"
        ),
    }
    for key, actual in model_hashes.items():
        if actual != model_settings[key]:
            raise SystemExit(f"model identity drift for {key}")

    receipt = load(args.dataset_receipt)
    if receipt["output_sha256"] != sha256(args.dataset):
        raise SystemExit("sample hash does not match receipt")
    if receipt["dataset_manifest_sha256"] != plan["dataset"]["manifest_sha256"]:
        raise SystemExit("dataset manifest hash drift")
    if receipt["holdout"] != plan["dataset"]["holdout"]:
        raise SystemExit("holdout exclusion receipt drift")
    if receipt["rows"] < plan["training"]["minimum_sample_rows"]:
        raise SystemExit("insufficient deterministic training rows")

    challenges = load(args.challenges)
    task_ids = [str(value) for value in plan["evaluation"]["task_ids"]]
    tasks = {task_id: challenge_only(challenges[task_id], task_id) for task_id in task_ids}
    training = plan["training"]
    evaluation = plan["evaluation"]
    checkpoints = sorted({int(value) for value in training["evaluation_checkpoints"]})
    total_steps = int(training["steps"])
    if checkpoints[0] != 0 or checkpoints[-1] != total_steps:
        raise SystemExit("evaluation checkpoints must include zero and final step")

    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output_dir / "protocol.json",
        {
            "protocol": plan["protocol"],
            "plan_sha256": sha256(args.plan),
            "dataset_sha256": sha256(args.dataset),
            "dataset_receipt_sha256": sha256(args.dataset_receipt),
            "challenges_sha256": sha256(args.challenges),
            "evaluation_task_ids": task_ids,
            "solution_file_argument_supported": False,
            "test_outputs_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "runtime_versions": runtime_versions,
            "model_hashes": model_hashes,
        },
    )

    table = parquet.read_table(args.dataset, columns=["puzzle_name", "messages"])
    rows = table.to_pylist()
    if len(rows) != receipt["rows"]:
        raise SystemExit("sample row count drift")
    valid_rows = []
    rejected_rows = []
    for row_index, row in enumerate(rows):
        try:
            task = messages_to_task(row["messages"])
        except Exception as exc:
            rejected_rows.append({"row_index": row_index, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        valid_rows.append(
            {
                "row_index": row_index,
                "puzzle_name": str(row["puzzle_name"]),
                "task": task,
            }
        )
    if len(valid_rows) < int(training["minimum_valid_rows"]):
        raise SystemExit(f"only {len(valid_rows)} valid rows in deterministic sample")
    atomic_json(
        output_dir / "data_admission.json",
        {
            "sample_rows": len(rows),
            "valid_rows": len(valid_rows),
            "rejected_rows": len(rejected_rows),
            "rejection_examples": rejected_rows[:20],
            "source_rows": receipt["source_rows"],
        },
    )

    started = time.time()
    seed = int(training["seed"])
    torch.manual_seed(seed)
    loaded = _load_model(
        str(args.model),
        {
            "architects_llada_dtype": model_settings.get("dtype", "bf16"),
            "architects_llada_device_map": model_settings.get("device_map", "single_cuda"),
            "architects_llada_disable_flash_attention": bool(
                model_settings.get("disable_flash_attention", False)
            ),
            "architects_llada_recursive_wrapper_source": str(
                model_settings.get("wrapper_source") or ""
            ),
        },
        {"architects_llada_recursions": int(evaluation["recursions"])},
    )
    base = loaded.model.mlm
    quantization_config = getattr(base.config, "quantization_config", None)
    if quantization_config is not None:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        loaded.model.mlm = base
    modeling_module = sys.modules[type(base.model).__module__]
    strategy = modeling_module.ActivationCheckpointingStrategy(str(training["activation_checkpointing"]))
    base.model.set_activation_checkpointing(strategy)
    adapter = get_peft_model(
        base,
        LoraConfig(
            target_modules=[str(value) for value in training["target_modules"]],
            r=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            lora_dropout=float(training["lora_dropout"]),
            bias="none",
            use_rslora=bool(training["use_rslora"]),
        ),
    )
    loaded.model.mlm = adapter
    trainable = sum(parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in adapter.parameters())
    parameters = [(name, parameter) for name, parameter in adapter.named_parameters() if parameter.requires_grad]
    normal = [parameter for name, parameter in parameters if "wte" not in name and "ff_out" not in name]
    embedding = [parameter for name, parameter in parameters if "wte" in name or "ff_out" in name]
    optimizer = torch.optim.AdamW(
        [
            {"params": normal, "lr": float(training["learning_rate"])},
            {"params": embedding, "lr": float(training["embedding_learning_rate"])},
        ],
        betas=tuple(float(value) for value in training["betas"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(training["warmup_steps"]),
        num_training_steps=total_steps,
        num_cycles=float(training["cosine_cycles"]),
    )

    order = list(range(len(valid_rows)))
    order_rng = random.Random(seed)
    order_rng.shuffle(order)
    cursor = 0
    epoch = 0
    gradient_accumulation = int(training["gradient_accumulation_steps"])
    submissions = {str(step): {} for step in checkpoints}
    training_rows = []
    run_peak_allocated = 0
    run_peak_reserved = 0

    for step in range(total_steps + 1):
        if step in checkpoints:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            base.model.set_activation_checkpointing(None)
            loaded.model.eval()
            for task_offset, task_id in enumerate(task_ids):
                predicted, _ = inference_for_task(
                    loaded,
                    tasks[task_id],
                    task_id,
                    recursions=int(evaluation["recursions"]),
                    augmentations=int(evaluation["infer_augs"]),
                    batch_size=int(evaluation["batch_size"]),
                    seed=int(evaluation["seed"]) + task_offset * 1000,
                )
                submissions[str(step)][task_id] = predicted
            atomic_json(output_dir / f"submission_step_{step}.json", submissions[str(step)])
            save_checkpoint(
                output_dir=output_dir,
                step=step,
                adapter=adapter,
                optimizer=optimizer,
                scheduler=scheduler,
                data_state={"epoch": epoch, "cursor": cursor, "order": order},
                save_optimizer=step == total_steps,
            )
            atomic_json(
                output_dir / "progress.json",
                {"status": "evaluated", "step": step, "epoch": epoch, "cursor": cursor},
            )
            print(f"checkpoint={step} evaluation_complete", flush=True)
        if step == total_steps:
            break

        base.model.set_activation_checkpointing(strategy)
        loaded.model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        accumulated_loss = 0.0
        accumulated_accuracy = 0.0
        accumulated_masked = 0
        examples = []
        for micro_step in range(gradient_accumulation):
            if cursor >= len(order):
                epoch += 1
                cursor = 0
                order_rng = random.Random(seed + epoch)
                order_rng.shuffle(order)
            row = valid_rows[order[cursor]]
            cursor += 1
            micro_seed = seed + step * 100000 + micro_step
            batch, masked_tokens = masked_training_batch(
                loaded,
                row["task"],
                micro_seed,
                int(training["training_pairs_per_step"]),
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = adapter(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    return_dict=True,
                )
                masked = batch["masked"]
                token_loss = functional.cross_entropy(
                    outputs.logits[masked], batch["labels"][masked], reduction="none"
                )
                raw_loss = (token_loss * batch["loss_weight"][masked]).sum()
                loss = raw_loss / gradient_accumulation
            loss.backward()
            with torch.no_grad():
                accuracy = float(
                    (outputs.logits[masked].argmax(-1) == batch["labels"][masked]).float().mean()
                )
            accumulated_loss += float(raw_loss.detach())
            accumulated_accuracy += accuracy
            accumulated_masked += masked_tokens
            examples.append(row["puzzle_name"])
            del outputs, token_loss, raw_loss, loss, batch, masked
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(training["max_grad_norm"]))
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        run_peak_allocated = max(run_peak_allocated, peak_allocated)
        run_peak_reserved = max(run_peak_reserved, peak_reserved)
        row = {
            "step": step + 1,
            "loss": accumulated_loss / gradient_accumulation,
            "masked_token_accuracy": accumulated_accuracy / gradient_accumulation,
            "masked_tokens": accumulated_masked,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "examples": examples,
            "epoch": epoch,
            "cursor": cursor,
            "cuda_peak_allocated_bytes": peak_allocated,
            "cuda_peak_reserved_bytes": peak_reserved,
        }
        training_rows.append(row)
        if step == 0 or (step + 1) % int(training["logging_steps"]) == 0:
            print(
                f"train_step={step + 1}/{total_steps} loss={row['loss']:.6f} "
                f"accuracy={row['masked_token_accuracy']:.4f} masked={accumulated_masked} "
                f"reserved={peak_reserved}",
                flush=True,
            )
            atomic_json(output_dir / "training_metrics.json", training_rows)
            atomic_json(
                output_dir / "progress.json",
                {"status": "training", "step": step + 1, "epoch": epoch, "cursor": cursor},
            )
        del row

    atomic_json(output_dir / "training_metrics.json", training_rows)
    atomic_json(
        output_dir / "run.json",
        {
            "status": "complete",
            "steps": total_steps,
            "evaluation_checkpoints": checkpoints,
            "evaluation_task_ids": task_ids,
            "training_sample_rows": len(rows),
            "valid_training_rows": len(valid_rows),
            "trainable_parameters": trainable,
            "base_parameters": total,
            "gradient_accumulation_steps": gradient_accumulation,
            "training_pairs_per_step": int(training["training_pairs_per_step"]),
            "activation_checkpointing": str(training["activation_checkpointing"]),
            "cuda_peak_allocated_bytes": run_peak_allocated,
            "cuda_peak_reserved_bytes": run_peak_reserved,
            "wall_seconds": time.time() - started,
            "query_labels_used_for_training": False,
            "submissions": {str(step): f"submission_step_{step}.json" for step in checkpoints},
        },
    )
    (output_dir / "COMPLETE").write_text(f"{time.time()}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
