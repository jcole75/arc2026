#!/usr/bin/env python3
"""Query-only NVARC Qwen TTT with a factorized task/augmentation soft ID.

Each TTT batch contains every demonstration pair from one consistently
augmented view.  All pairs in that view receive the same composite prompt:
``task_prompt + augmentation_residual[view]``.  The Qwen weights remain frozen.
The test prompt contains only the composite soft ID and the transformed input
board.  Solutions are opened only after submission.json is atomically written.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from peft import MultitaskPromptTuningConfig, TaskType, get_peft_model
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-ids", help="Comma-separated IDs; default is every task")
    parser.add_argument("--mode", choices=("shared", "factorized", "flat"), default="factorized")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--virtual-tokens", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--unfreeze-last-layers", type=int, default=0)
    parser.add_argument("--model-learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-new-tokens", type=int, default=920)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=8)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid_text(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def prompt_text(grid: list[list[int]]) -> str:
    return f"<|im_start|>user\n{grid_text(grid)}<|im_end|><|im_start|>assistant\n"


def reply_text(grid: list[list[int]]) -> str:
    return f"{grid_text(grid)}<|im_end|>"


def dihedral(array: np.ndarray, index: int) -> np.ndarray:
    index = int(index) % 8
    if index < 4:
        return np.rot90(array, k=index)
    return np.rot90(array.T, k=index - 4)


def inverse_dihedral(array: np.ndarray, index: int) -> np.ndarray:
    target = np.asarray(array)
    for candidate in range(8):
        probe = np.arange(35).reshape(5, 7)
        if np.array_equal(dihedral(dihedral(probe, index), candidate), probe):
            return dihedral(target, candidate)
    raise AssertionError(f"No inverse for dihedral view {index}")


def apply_color(array: np.ndarray, permutation: tuple[int, ...]) -> np.ndarray:
    return np.asarray(permutation, dtype=np.int64)[np.asarray(array, dtype=np.int64)]


def invert_color(array: np.ndarray, permutation: tuple[int, ...]) -> np.ndarray:
    inverse = np.argsort(np.asarray(permutation, dtype=np.int64))
    return inverse[np.asarray(array, dtype=np.int64)]


def make_views(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    views = []
    for index in range(count):
        if index == 0:
            permutation = tuple(range(10))
        else:
            values = list(range(10))
            rng.shuffle(values)
            permutation = tuple(values)
        views.append({"id": index, "dihedral": index % 8, "permutation": permutation})
    return views


def transform_grid(grid: list[list[int]], view: dict[str, Any]) -> list[list[int]]:
    array = np.asarray(grid, dtype=np.int64)
    return apply_color(dihedral(array, int(view["dihedral"])), view["permutation"]).tolist()


def inverse_grid(grid: list[list[int]], view: dict[str, Any]) -> list[list[int]]:
    array = invert_color(np.asarray(grid, dtype=np.int64), view["permutation"])
    return inverse_dihedral(array, int(view["dihedral"])).tolist()


class FactorizedPromptEmbedding(nn.Module):
    def __init__(
        self,
        *,
        views: int,
        virtual_tokens: int,
        token_dim: int,
        initial: torch.Tensor,
        mode: str,
        projection_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.virtual_tokens = virtual_tokens
        self.token_dim = token_dim
        self.low_rank = projection_weight is not None
        if projection_weight is None:
            initial = initial.detach().float().reshape(1, token_dim).repeat(virtual_tokens, 1)
            # PEFT inspects ``embedding.weight.device`` while materializing virtual
            # tokens, so retain that conventional attribute while using its weight
            # as the task-shared component.
            self.embedding = nn.Embedding(virtual_tokens, token_dim)
            with torch.no_grad():
                self.embedding.weight.copy_(initial)
            self.augmentation = nn.Parameter(torch.zeros(views, virtual_tokens, token_dim))
            self.projection = None
        else:
            if projection_weight.ndim != 2:
                raise ValueError("conditioning projection must be a matrix")
            output_dim, id_dim = projection_weight.shape
            if output_dim != virtual_tokens * token_dim:
                raise ValueError("conditioning projection output does not match prompt dimensions")
            self.embedding = nn.Embedding(1, id_dim)
            self.augmentation = nn.Parameter(torch.zeros(views, id_dim))
            self.projection = nn.Linear(id_dim, output_dim, bias=False)
            with torch.no_grad():
                self.embedding.weight.zero_()
                self.projection.weight.copy_(projection_weight.float())
            self.projection.requires_grad_(False)
        self.mode = mode
        if mode == "shared":
            self.augmentation.requires_grad_(False)
        elif mode == "flat":
            self.embedding.weight.requires_grad_(False)

    def forward(self, indices: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        del indices
        batch = int(task_ids.shape[0])
        if self.low_rank:
            shared = self.embedding.weight.expand(batch, -1)
            residual = self.augmentation.index_select(0, task_ids)
            combined = residual if self.mode == "flat" else shared + residual
            return self.projection(combined).reshape(
                batch, self.virtual_tokens, self.token_dim
            )
        shared = self.embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        residual = self.augmentation.index_select(0, task_ids)
        if self.mode == "flat":
            return residual
        return shared + residual


def tokenize_training_batch(tokenizer: Any, pairs: list[dict[str, Any]], view: dict[str, Any], device: torch.device):
    encoded_rows = []
    for pair in pairs:
        source = transform_grid(pair["input"], view)
        target = transform_grid(pair["output"], view)
        prompt = prompt_text(source)
        full = prompt + reply_text(target)
        input_ids = tokenizer(full, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        labels = input_ids.clone()
        labels[: int(prompt_ids.numel())] = -100
        encoded_rows.append((input_ids, labels))
    max_len = max(int(row[0].numel()) for row in encoded_rows)
    pad_id = int(tokenizer.pad_token_id)
    input_batch, label_batch, masks = [], [], []
    for input_ids, labels in encoded_rows:
        pad = max_len - int(input_ids.numel())
        input_batch.append(torch.nn.functional.pad(input_ids, (0, pad), value=pad_id))
        label_batch.append(torch.nn.functional.pad(labels, (0, pad), value=-100))
        masks.append(torch.nn.functional.pad(torch.ones_like(input_ids), (0, pad), value=0))
    return {
        "input_ids": torch.stack(input_batch).to(device),
        "attention_mask": torch.stack(masks).to(device),
        "labels": torch.stack(label_batch).to(device),
        "task_ids": torch.full((len(encoded_rows),), int(view["id"]), dtype=torch.long, device=device),
    }


def parse_generated(tokenizer: Any, token_ids: torch.Tensor) -> list[list[int]] | None:
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    rows = []
    for line in text.strip().splitlines():
        digits = [int(char) for char in line if char.isdigit()]
        if digits:
            rows.append(digits)
    if not rows or len(rows) > 30 or any(len(row) != len(rows[0]) for row in rows):
        return None
    if len(rows[0]) > 30:
        return None
    return rows


def atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def score_submission(
    solution_path: Path, submission: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
    solutions = json.loads(solution_path.read_text(encoding="utf-8"))
    query_hits = task_hits = total_queries = 0
    per_task = {}
    for task_id in task_ids:
        expected_rows = solutions[task_id]
        outputs = submission.get(task_id, [])
        task_ok = True
        hits = 0
        for index, expected in enumerate(expected_rows):
            total_queries += 1
            candidates = outputs[index] if index < len(outputs) else {}
            ok = any(candidates.get(name) == expected for name in ("attempt_1", "attempt_2"))
            hits += int(ok)
            query_hits += int(ok)
            task_ok = task_ok and ok
        task_hits += int(task_ok)
        per_task[task_id] = {"query_hits": hits, "queries": len(expected_rows), "solved": task_ok}
    return {
        "query_hits": query_hits,
        "total_queries": total_queries,
        "task_hits": task_hits,
        "total_tasks": len(task_ids),
        "per_task": per_task,
    }


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    if args.views < 1 or args.virtual_tokens < 1 or args.steps < 1 or args.unfreeze_last_layers < 0:
        raise ValueError("views, virtual tokens, and steps must be positive")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "COMPLETE").unlink(missing_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    requested = [item for item in (args.task_ids or "").split(",") if item] or sorted(challenges)
    missing = sorted(set(requested) - set(challenges))
    if missing:
        raise KeyError(f"Unknown task IDs: {missing}")
    views = make_views(args.views, args.seed)
    receipt = {
        "model": str(args.model.resolve()),
        "challenges": str(args.challenges.resolve()),
        "challenge_sha256": sha256(args.challenges.resolve()),
        "task_ids": requested,
        "mode": args.mode,
        "views": views,
        "virtual_tokens": args.virtual_tokens,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "unfreeze_last_layers": args.unfreeze_last_layers,
        "model_learning_rate": args.model_learning_rate,
        "seed": args.seed,
        "prompt_contract": "soft task+augmentation ID, visible input board only",
        "ttt_contract": "all demonstration pairs in one consistent augmented view share one composite ID",
    }
    atomic_json(run_dir / "config.json", receipt)
    started = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            attn_implementation="sdpa",
        )
        base.config.use_cache = True
        config = MultitaskPromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=args.virtual_tokens,
            num_tasks=args.views,
            num_ranks=1,
            prompt_tuning_init="RANDOM",
            tokenizer_name_or_path=str(args.model),
        )
        model = get_peft_model(base, config)
        token_dim = int(base.config.hidden_size)
        initial = base.get_input_embeddings().weight.detach().float().mean(dim=0).cpu()
        prompt_module = FactorizedPromptEmbedding(
            views=args.views,
            virtual_tokens=args.virtual_tokens,
            token_dim=token_dim,
            initial=initial,
            mode=args.mode,
        ).to(base.device)
        model.prompt_encoder["default"] = prompt_module
        initial_state = {key: value.detach().cpu().clone() for key, value in prompt_module.state_dict().items()}
        adapted_base_params: list[tuple[str, nn.Parameter]] = []
        if args.unfreeze_last_layers:
            layers = list(base.model.layers)
            if args.unfreeze_last_layers > len(layers):
                raise ValueError(
                    f"Requested {args.unfreeze_last_layers} layers but model has {len(layers)}"
                )
            for layer in layers[-args.unfreeze_last_layers :]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)
            adapted_base_params = [
                (name, parameter)
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and not name.startswith("prompt_encoder.")
            ]
        initial_base_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in adapted_base_params
        }
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        prompt_trainable = sum(parameter.numel() for parameter in prompt_module.parameters() if parameter.requires_grad)
        print(
            f"Loaded {args.model}; trainable={trainable} prompt={prompt_trainable} "
            f"last_layers={args.unfreeze_last_layers}",
            flush=True,
        )

        submission: dict[str, list[dict[str, Any]]] = {}
        task_reports = []
        for task_id in requested:
            task_start = time.perf_counter()
            prompt_module.load_state_dict(initial_state, strict=True)
            with torch.no_grad():
                for name, parameter in adapted_base_params:
                    parameter.copy_(initial_base_state[name].to(parameter.device))
            prompt_module.train()
            optimizer_groups = [
                {
                    "params": [parameter for parameter in prompt_module.parameters() if parameter.requires_grad],
                    "lr": args.learning_rate,
                    "weight_decay": 0.0,
                }
            ]
            if adapted_base_params:
                optimizer_groups.append(
                    {
                        "params": [parameter for _, parameter in adapted_base_params],
                        "lr": args.model_learning_rate,
                        "weight_decay": 0.0,
                    }
                )
            optimizer = torch.optim.AdamW(optimizer_groups)
            pairs = list(challenges[task_id]["train"])
            if not pairs:
                raise ValueError(f"{task_id}: no demonstrations")
            losses = []
            model.train()
            for step in range(args.steps):
                view = views[step % len(views)]
                batch = tokenize_training_batch(tokenizer, pairs, view, base.device)
                optimizer.zero_grad(set_to_none=True)
                output = model(**batch)
                loss = output.loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{task_id}: nonfinite loss at step {step + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
                )
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                    print(f"[TTT] {task_id} step={step + 1}/{args.steps} loss={losses[-1]:.5f}", flush=True)

            model.eval()
            per_query_candidates: list[list[list[list[int]]]] = [
                [] for _ in challenges[task_id]["test"]
            ]
            valid_views = 0
            with torch.no_grad():
                for view in views:
                    for query_index, query in enumerate(challenges[task_id]["test"]):
                        transformed = transform_grid(query["input"], view)
                        encoded = tokenizer(
                            prompt_text(transformed), add_special_tokens=False, return_tensors="pt"
                        ).to(base.device)
                        generated = model.generate(
                            **encoded,
                            task_ids=torch.tensor([int(view["id"])], device=base.device),
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            eos_token_id=int(tokenizer.eos_token_id),
                            pad_token_id=int(tokenizer.pad_token_id),
                        )
                        continuation = generated[0, int(encoded["input_ids"].shape[1]):]
                        parsed = parse_generated(tokenizer, continuation)
                        if parsed is not None:
                            canonical = inverse_grid(parsed, view)
                            per_query_candidates[query_index].append(canonical)
                            valid_views += 1
            task_output = []
            for candidates in per_query_candidates:
                counts = Counter(json.dumps(grid, separators=(",", ":")) for grid in candidates)
                ranked = [json.loads(value) for value, _ in counts.most_common(2)]
                fallback = challenges[task_id]["test"][len(task_output)]["input"]
                while len(ranked) < 2:
                    ranked.append(fallback)
                task_output.append({"attempt_1": ranked[0], "attempt_2": ranked[1]})
            submission[task_id] = task_output
            task_report = {
                "task_id": task_id,
                "support_pairs": len(pairs),
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "valid_views": valid_views,
                "requested_views": args.views * len(task_output),
                "seconds": time.perf_counter() - task_start,
            }
            task_reports.append(task_report)
            atomic_json(run_dir / "submission.partial.json", submission)
            atomic_json(
                run_dir / "progress.json",
                {"completed": len(task_reports), "total": len(requested), "tasks": task_reports},
            )
            print(
                f"[TASK] {task_id} valid={valid_views}/{task_report['requested_views']} "
                f"seconds={task_report['seconds']:.1f}",
                flush=True,
            )

        submission_path = run_dir / "submission.json"
        atomic_json(submission_path, submission)
        score = (
            score_submission(args.solutions.resolve(), submission, requested)
            if args.solutions
            else None
        )
        result = {
            **receipt,
            "status": "complete",
            "trainable_parameters": trainable,
            "prompt_trainable_parameters": prompt_trainable,
            "elapsed_seconds": time.perf_counter() - started,
            "score": score,
            "task_reports": task_reports,
            "submission_sha256": sha256(submission_path),
        }
        atomic_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").touch()
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        (run_dir / "FAILED").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
