#!/usr/bin/env python3
"""Train one checkpointed natural-rollout DPO arm on public ARC-2 tasks only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

from train_qwen38_verified_teacher_mix_lora import (
    PINNED_MODEL_MARKER_SHA256,
    PINNED_MODEL_REVISION,
    check_model,
    durable_json,
    enable_checkpointing,
    linear_targets,
    load_model,
    sha256_file,
    sha256_text,
)


SCHEMA = "qwen38-natural-dpo-checkpoint-arm-v1"
MAX_LENGTH = 8192
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_UPDATES = 2
LORA_ALPHA_MULTIPLIER = 2
SEED = 20260901


@dataclass(frozen=True)
class Sequence:
    input_ids: list[int]
    prompt_tokens: int

    @property
    def completion_tokens(self) -> int:
        return len(self.input_ids) - self.prompt_tokens


@dataclass(frozen=True)
class Pair:
    pair_id: str
    task_id: str
    pair_type: str
    split: str
    chosen: Sequence
    rejected: Sequence


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def verify_manifest(root: Path, expected_sha256: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha256:
        raise RuntimeError("corpus manifest hash mismatch")
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file hash mismatch: {relative}")


def code_contract(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: empty code")
    compile(value, f"<{label}>", "exec")
    if "def transform(" not in value:
        raise ValueError(f"{label}: missing transform")
    return value


def read_rows(corpus: Path) -> list[dict[str, Any]]:  # noqa: PLR0912
    rows = [
        json.loads(line)
        for line in (corpus / "dpo_pairs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError("empty natural preference corpus")
    seen_pairs: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows):
        label = f"pair[{index}]"
        if row.get("format_version") != "qwen38-natural-direct-dpo-pairs-v1":
            raise ValueError(f"{label}: schema drift")
        if row.get("split") not in {"train", "validation"}:
            raise ValueError(f"{label}: invalid split")
        if row.get("pair_type") not in {
            "natural_exact_over_executable_wrong",
            "natural_exact_over_train_exact_test_wrong",
            "natural_shorter_exact_over_longer_exact",
        }:
            raise ValueError(f"{label}: invalid pair type")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{label}: invalid prompt")
        lowered = prompt.lower()
        if "arc-agi-2_evaluation" in lowered or "evaluation_solutions" in lowered:
            raise ValueError(f"{label}: forbidden evaluation marker")
        chosen = code_contract(row.get("chosen"), f"{label}.chosen")
        rejected = code_contract(row.get("rejected"), f"{label}.rejected")
        if sha256_text(chosen) != row.get("chosen_sha256"):
            raise ValueError(f"{label}: chosen hash mismatch")
        if sha256_text(rejected) != row.get("rejected_sha256"):
            raise ValueError(f"{label}: rejected hash mismatch")
        chosen_verification = row.get("chosen_verification", {})
        rejected_verification = row.get("rejected_verification", {})
        if chosen_verification.get("execution_ok") is not True:
            raise ValueError(f"{label}: chosen not executable")
        if chosen_verification.get("all_exact") is not True:
            raise ValueError(f"{label}: chosen not exact")
        if rejected_verification.get("execution_ok") is not True:
            raise ValueError(f"{label}: rejected not executable")
        brevity_pair = row["pair_type"] == "natural_shorter_exact_over_longer_exact"
        if rejected_verification.get("all_exact") is not brevity_pair:
            raise ValueError(f"{label}: rejected exactness contradicts pair type")
        if brevity_pair:
            chosen_tokens = row.get("chosen_completion_tokens")
            rejected_tokens = row.get("rejected_completion_tokens")
            if not isinstance(chosen_tokens, int) or not isinstance(rejected_tokens, int):
                raise ValueError(f"{label}: missing brevity token accounting")
            if chosen_tokens >= rejected_tokens:
                raise ValueError(f"{label}: chosen is not shorter")
        key = (str(row["task_id"]), row["chosen_sha256"], row["rejected_sha256"])
        if key in seen_pairs:
            raise ValueError(f"{label}: duplicate pair")
        seen_pairs.add(key)
    train_tasks = {str(row["task_id"]) for row in rows if row["split"] == "train"}
    validation_tasks = {
        str(row["task_id"]) for row in rows if row["split"] == "validation"
    }
    if train_tasks & validation_tasks:
        raise RuntimeError("train/validation task overlap")
    if len(train_tasks) < 12 or len(validation_tasks) < 3:
        raise RuntimeError("natural corpus split is too small for a held-out gate")
    return rows


def tokenize_sequence(tokenizer: Any, prompt: str, code: str) -> Sequence:
    user = [{"role": "user", "content": prompt}]
    conversation = [*user, {"role": "assistant", "content": code}]
    prefix_text = tokenizer.apply_chat_template(
        user, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    if not full_text.startswith(prefix_text):
        raise RuntimeError("assistant conversation does not preserve prefix")
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
    input_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if input_ids[: len(prefix_ids)] != prefix_ids:
        raise RuntimeError("assistant tokenization does not preserve prefix")
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(f"sequence exceeds {MAX_LENGTH}: {len(input_ids)}")
    result = Sequence(list(map(int, input_ids)), len(prefix_ids))
    if result.completion_tokens <= 0:
        raise ValueError("zero completion tokens")
    return result


def make_pairs(tokenizer: Any, rows: list[dict[str, Any]]) -> list[Pair]:
    result = []
    for row in rows:
        pair_id = sha256_text(
            f"{row['task_id']}:{row['chosen_sha256']}:{row['rejected_sha256']}"
        )
        result.append(
            Pair(
                pair_id=pair_id,
                task_id=str(row["task_id"]),
                pair_type=str(row["pair_type"]),
                split=str(row["split"]),
                chosen=tokenize_sequence(tokenizer, row["prompt"], row["chosen"]),
                rejected=tokenize_sequence(tokenizer, row["prompt"], row["rejected"]),
            )
        )
    return result


def padded_batch(
    sequences: list[Sequence], pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lengths = [len(row.input_ids) for row in sequences]
    width = max(lengths)
    ids = torch.full((len(sequences), width), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    for index, row in enumerate(sequences):
        length = len(row.input_ids)
        ids[index, :length] = torch.tensor(row.input_ids, dtype=torch.long, device=device)
        mask[index, :length] = 1
    return ids, mask, lengths


def completion_logps(
    model: Any,
    sequences: list[Sequence],
    pad_token_id: int,
    device: torch.device,
    normalization: str,
) -> torch.Tensor:
    ids, attention, lengths = padded_batch(sequences, pad_token_id, device)
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    token_logps = torch.gather(
        F.log_softmax(logits[:, :-1, :], dim=-1), 2, ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1)
    values = []
    for index, (row, length) in enumerate(zip(sequences, lengths, strict=True)):
        selected = token_logps[index, row.prompt_tokens - 1 : length - 1]
        value = selected.sum() if normalization == "dpo_summed_logp" else selected.mean()
        values.append(value)
    return torch.stack(values)


def pair_logps(
    model: Any,
    pair: Pair,
    pad_token_id: int,
    device: torch.device,
    normalization: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = completion_logps(
        model, [pair.chosen, pair.rejected], pad_token_id, device, normalization
    )
    return values[0], values[1]


@torch.no_grad()
def cache_reference(
    model: Any,
    pairs: list[Pair],
    pad_token_id: int,
    device: torch.device,
    normalization: str,
    progress_path: Path,
) -> dict[str, tuple[float, float]]:
    model.eval()
    result = {}
    started = time.perf_counter()
    for index, pair in enumerate(pairs, start=1):
        chosen, rejected = pair_logps(
            model, pair, pad_token_id, device, normalization
        )
        result[pair.pair_id] = (
            float(chosen.detach().float().cpu()),
            float(rejected.detach().float().cpu()),
        )
        durable_json(
            progress_path,
            {
                "status": "running",
                "phase": "reference_cache",
                "pair": index,
                "pairs_total": len(pairs),
                "task_id": pair.task_id,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
    return result


@torch.no_grad()
def preference_metrics(
    model: Any,
    pairs: list[Pair],
    reference: dict[str, tuple[float, float]],
    pad_token_id: int,
    device: torch.device,
    normalization: str,
) -> dict[str, Any]:
    model.eval()
    rows = []
    for pair in pairs:
        chosen, rejected = pair_logps(
            model, pair, pad_token_id, device, normalization
        )
        policy_margin = float((chosen - rejected).detach().float().cpu())
        ref_chosen, ref_rejected = reference[pair.pair_id]
        relative_margin = policy_margin - (ref_chosen - ref_rejected)
        rows.append((pair.task_id, policy_margin, relative_margin))
    by_task: dict[str, list[tuple[float, float]]] = {}
    for task_id, policy_margin, relative_margin in rows:
        by_task.setdefault(task_id, []).append((policy_margin, relative_margin))
    task_policy = [sum(value[0] for value in group) / len(group) for group in by_task.values()]
    task_relative = [sum(value[1] for value in group) / len(group) for group in by_task.values()]
    return {
        "pairs": len(rows),
        "tasks": len(by_task),
        "pair_policy_preference_accuracy": sum(row[1] > 0 for row in rows) / len(rows),
        "pair_reference_relative_accuracy": sum(row[2] > 0 for row in rows) / len(rows),
        "task_macro_policy_preference_accuracy": sum(value > 0 for value in task_policy)
        / len(task_policy),
        "task_macro_reference_relative_accuracy": sum(value > 0 for value in task_relative)
        / len(task_relative),
        "mean_policy_margin": sum(row[1] for row in rows) / len(rows),
        "mean_reference_relative_margin": sum(row[2] for row in rows) / len(rows),
    }


def check_plan(path: Path, arm_id: str, args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    plan = load_json(path)
    arms = {row["id"]: row for row in plan["checkpointed_phase1_arms"]}
    if arm_id not in arms:
        raise RuntimeError("arm missing from preregistered plan")
    arm = arms[arm_id]
    expected = {
        "loss": args.loss,
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
    }
    for key, value in expected.items():
        if arm.get(key) != value:
            raise RuntimeError(f"arm plan mismatch: {key}")
    if plan.get("checkpoints") != args.checkpoints:
        raise RuntimeError("checkpoint plan mismatch")
    return plan, sha256_file(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", type=Path, required=True)
    result.add_argument("--corpus", type=Path, required=True)
    result.add_argument("--expected-corpus-manifest-sha256", required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--arm-id", required=True)
    result.add_argument("--loss", choices=["dpo_summed_logp", "dpo_mean_token_logp"], required=True)
    result.add_argument("--beta", type=float, required=True)
    result.add_argument("--learning-rate", type=float, required=True)
    result.add_argument("--lora-r", type=int, required=True)
    result.add_argument("--checkpoints", type=int, nargs="+", default=[4, 8, 16, 32])
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--progress-path", type=Path, required=True)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    if args.checkpoints != sorted(set(args.checkpoints)) or args.checkpoints[0] <= 0:
        raise ValueError("invalid checkpoints")
    max_updates = args.checkpoints[-1]
    check_model(args.model_path)
    verify_manifest(args.corpus, args.expected_corpus_manifest_sha256)
    receipt = load_json(args.corpus / "receipt.json")
    if receipt.get("status") != "PASS" or receipt.get("gate", {}).get("passed") is not True:
        raise RuntimeError("natural corpus gate did not pass")
    policy = receipt.get("policy", {})
    if (
        policy.get("public_arc2_training_only") is not True
        or policy.get("evaluation_or_holdout_labels_used") is not False
        or policy.get("task_disjoint_train_validation") is not True
    ):
        raise RuntimeError("natural corpus label-safety contract failed")
    rows = read_rows(args.corpus)
    _plan, plan_sha = check_plan(args.plan_path, args.arm_id, args)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pairs = make_pairs(tokenizer, rows)
    training = [pair for pair in pairs if pair.split == "train"]
    validation = [pair for pair in pairs if pair.split == "validation"]
    longest = max(
        (len(sequence.input_ids), pair.task_id, kind)
        for pair in pairs
        for kind, sequence in (("chosen", pair.chosen), ("rejected", pair.rejected))
    )
    preflight = {
        "status": "PASS",
        "arm_id": args.arm_id,
        "plan_sha256": plan_sha,
        "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "training_tasks": len({pair.task_id for pair in training}),
        "validation_tasks": len({pair.task_id for pair in validation}),
        "longest_tokens": longest[0],
        "longest_task_id": longest[1],
        "longest_kind": longest[2],
        "checkpoints": args.checkpoints,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    args.output_dir.mkdir(parents=True)
    durable_json(args.output_dir / "preflight.json", preflight)
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model, tokenizer = load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    pad_token_id = int(tokenizer.pad_token_id)
    reference = cache_reference(
        model, pairs, pad_token_id, device, args.loss, args.progress_path
    )
    base_validation = preference_metrics(
        model, validation, reference, pad_token_id, device, args.loss
    )

    from peft import LoraConfig, TaskType, get_peft_model

    targets = linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * LORA_ALPHA_MULTIPLIER,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    enable_checkpointing(model)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)

    def scale(step: int) -> float:
        if step < WARMUP_UPDATES:
            return float(step + 1) / WARMUP_UPDATES
        return max(0.0, float(max_updates - step) / (max_updates - WARMUP_UPDATES))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    order = list(range(len(training)))
    random.Random(SEED).shuffle(order)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = []
    checkpoint_metrics = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for update in range(1, max_updates + 1):
        losses = []
        preferred = []
        for microbatch in range(1, GRADIENT_ACCUMULATION_STEPS + 1):
            position = (update - 1) * GRADIENT_ACCUMULATION_STEPS + microbatch - 1
            pair = training[order[position % len(order)]]
            chosen, rejected = pair_logps(
                model, pair, pad_token_id, device, args.loss
            )
            ref_chosen, ref_rejected = reference[pair.pair_id]
            margin = (chosen - rejected) - (ref_chosen - ref_rejected)
            loss = -F.logsigmoid(args.beta * margin)
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"non-finite loss at {update}/{microbatch}")
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()
            losses.append(float(loss.detach().float().cpu()))
            preferred.append(float(margin.detach().float().cpu()) > 0)
            durable_json(
                args.progress_path,
                {
                    "status": "running",
                    "phase": "dpo_microbatch",
                    "arm_id": args.arm_id,
                    "update": update,
                    "microbatch": microbatch,
                    "task_id": pair.task_id,
                    "loss": losses[-1],
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "update": update,
            "loss": sum(losses) / len(losses),
            "reference_relative_accuracy": sum(preferred) / len(preferred),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        trace.append(row)
        print(json.dumps({"event": "optimizer_update", **row}, sort_keys=True), flush=True)
        if update in args.checkpoints:
            metrics = preference_metrics(
                model, validation, reference, pad_token_id, device, args.loss
            )
            checkpoint = args.output_dir / f"checkpoint-{update}"
            checkpoint.mkdir()
            model.save_pretrained(checkpoint / "adapter")
            durable_json(
                checkpoint / "metrics.json",
                {
                    "status": "complete",
                    "arm_id": args.arm_id,
                    "update": update,
                    "base_validation": base_validation,
                    "adapter_validation": metrics,
                },
            )
            checkpoint_metrics.append({"update": update, **metrics})
            model.train()
    torch.cuda.synchronize(device)
    peak_memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    durable_json(args.output_dir / "loss.json", {"status": "complete", "trace": trace})
    durable_json(
        args.output_dir / "checkpoint_metrics.json",
        {"status": "complete", "checkpoints": checkpoint_metrics},
    )
    import peft
    import transformers

    durable_json(
        args.output_dir / "training_receipt.json",
        {
            "status": "complete",
            "schema_version": SCHEMA,
            "arm_id": args.arm_id,
            "plan_sha256": plan_sha,
            "trainer_sha256": sha256_file(Path(__file__)),
            "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
            "model_revision": PINNED_MODEL_REVISION,
            "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
            "training_pairs": len(training),
            "validation_pairs": len(validation),
            "hyperparameters": {
                "loss": args.loss,
                "beta": args.beta,
                "learning_rate": args.learning_rate,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_r * LORA_ALPHA_MULTIPLIER,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "warmup_updates": WARMUP_UPDATES,
                "checkpoints": args.checkpoints,
                "seed": SEED,
            },
            "lora_target_modules": targets,
            "peak_memory_mib": peak_memory_mib,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "label_safety": {
                "public_arc2_training_only": True,
                "arc_evaluation_labels_used": False,
                "holdout_query_labels_used": False,
                "evaluation_time_adaptation": False,
            },
        },
    )
    if any(not math.isfinite(row["loss"]) for row in trace):
        raise RuntimeError("non-finite trace")
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_complete",
            "arm_id": args.arm_id,
            "output_dir": str(args.output_dir),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    (args.output_dir / "COMPLETE").write_text(
        f"arm_id={args.arm_id}\ntrainer_sha256={sha256_file(Path(__file__))}\n"
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(json.dumps({"event": "complete", "arm_id": args.arm_id}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
