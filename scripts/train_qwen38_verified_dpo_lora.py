#!/usr/bin/env python3
"""Run a small task-disjoint LoRA-DPO gate on verified public ARC programs.

The preference corpus is public ARC-2 training data only.  Evaluation/holdout
labels are forbidden.  Reference log-probabilities are cached from the frozen
base before LoRA is attached, so the gate needs only one 27B model allocation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

from train_qwen38_verified_teacher_mix_lora import (
    PINNED_MODEL_MARKER_SHA256,
    PINNED_MODEL_REVISION,
    check_model,
    code_contract,
    durable_json,
    enable_checkpointing,
    linear_targets,
    load_model,
    sha256_file,
    sha256_text,
)


SCHEMA = "qwen38-verified-public-dpo-lora-gate-v1"
MAX_LENGTH = 8_192
SEED = 20_260_901
MAX_UPDATES = 8
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 5e-6
WARMUP_UPDATES = 2
BETA = 0.1
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
MUTATION_MANIFEST_SHA256 = "4a5ddf7567e0fa5ccc33fefa0be9dbfd34f1ca80dc563a2abefdf941a09dede8"
MUTATION_PAIRS_SHA256 = "cefe9f4596b0abbdb053ddd420f5e97b5a909343f2ece68a6f6ba048e237f28f"
MUTATION_RECEIPT_SHA256 = "9ea15c7d5420ef533832d0d2d78afd3e201d9438a942fabc59ea511c0ad23179"
BREVITY_MANIFEST_SHA256 = "1a1664041997fed57deec0f5094d7ca8fe44e687bb09b232caff8985d334f1b2"
BREVITY_PAIRS_SHA256 = "d1c2f62632b5f22280f2a62818b46cbe0fd60d3c33b1951d85b62bd1c788d5a3"
BREVITY_RECEIPT_SHA256 = "7a60fea90ccb33c7867daa78594554cb4bf3091f409a47fa84390c8c1c6214e0"


@dataclass(frozen=True)
class Sequence:
    input_ids: list[int]
    prompt_tokens: int


@dataclass(frozen=True)
class Pair:
    task_id: str
    pair_type: str
    chosen: Sequence
    rejected: Sequence
    source: str

    @property
    def key(self) -> str:
        return f"{self.source}:{self.task_id}:{self.pair_type}"


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON: {path}") from exc


def verify_manifest(root: Path, expected_sha: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha:
        raise RuntimeError(f"corpus manifest hash mismatch: {root}")
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file hash mismatch: {path}")


def read_rows(root: Path, *, source: str) -> list[dict[str, Any]]:  # noqa: PLR0912
    rows = [
        json.loads(line)
        for line in (root / "dpo_pairs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"empty preference corpus: {root}")
    seen: set[str] = set()
    for index, row in enumerate(rows):
        label = f"{source}[{index}]"
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"{label}: invalid task_id")
        if task_id in seen:
            raise ValueError(f"{label}: duplicate task_id")
        seen.add(task_id)
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{label}: invalid prompt")
        if any(marker in prompt.lower() for marker in ("evaluation_solutions", "arc-agi-2_evaluation")):
            raise ValueError(f"{label}: forbidden evaluation marker")
        code_contract(row.get("chosen"), f"{label}.chosen")
        code_contract(row.get("rejected"), f"{label}.rejected")
        chosen = row.get("chosen_verification", {})
        rejected = row.get("rejected_verification", {})
        if chosen.get("all_exact") is not True or chosen.get("execution_ok") is not True:
            raise ValueError(f"{label}: chosen program is not verified exact")
        if source == "mutation":
            if rejected.get("execution_ok") is not True or rejected.get("all_exact") is not False:
                raise ValueError(f"{label}: mutation negative is not executable-wrong")
        elif source == "brevity":
            if rejected.get("all_exact") is not True:
                raise ValueError(f"{label}: brevity rejection is not exact")
            if len(row["chosen"]) >= len(row["rejected"]):
                raise ValueError(f"{label}: brevity preference is not shorter")
        else:
            raise ValueError(f"unknown source: {source}")
    return rows


def tokenize_sequence(tokenizer: Any, prompt: str, code: str) -> Sequence:
    user = [{"role": "user", "content": prompt}]
    conversation = [*user, {"role": "assistant", "content": code}]
    prefix_text = tokenizer.apply_chat_template(
        user,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not full_text.startswith(prefix_text):
        raise RuntimeError("assistant conversation does not preserve generation prefix")
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
    input_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if input_ids[: len(prefix_ids)] != prefix_ids:
        raise RuntimeError("assistant tokenization does not preserve generation prefix")
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(f"sequence exceeds {MAX_LENGTH} tokens: {len(input_ids)}")
    if len(input_ids) <= len(prefix_ids):
        raise ValueError("assistant completion has zero tokens")
    return Sequence(input_ids=list(map(int, input_ids)), prompt_tokens=len(prefix_ids))


def make_pairs(tokenizer: Any, rows: list[dict[str, Any]], source: str) -> list[Pair]:
    return [
        Pair(
            task_id=row["task_id"],
            pair_type=row["pair_type"],
            chosen=tokenize_sequence(tokenizer, row["prompt"], row["chosen"]),
            rejected=tokenize_sequence(tokenizer, row["prompt"], row["rejected"]),
            source=source,
        )
        for row in rows
    ]


def split_task_ids(mutation_rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    ordered = sorted(row["task_id"] for row in mutation_rows)
    validation = ordered[::5]
    training = [task_id for task_id in ordered if task_id not in set(validation)]
    if len(training) != 52 or len(validation) != 13:
        raise RuntimeError(f"unexpected split sizes: {len(training)}/{len(validation)}")
    return training, validation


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
) -> torch.Tensor:
    ids, attention, lengths = padded_batch(sequences, pad_token_id, device)
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    token_logps = torch.gather(
        F.log_softmax(logits[:, :-1, :], dim=-1),
        2,
        ids[:, 1:].unsqueeze(-1),
    ).squeeze(-1)
    values = []
    for index, (row, length) in enumerate(zip(sequences, lengths, strict=True)):
        # token_logps[:, position-1] predicts the token at ``position``.
        values.append(token_logps[index, row.prompt_tokens - 1 : length - 1].sum())
    return torch.stack(values)


def pair_logps(
    model: Any, pair: Pair, pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    values = completion_logps(model, [pair.chosen, pair.rejected], pad_token_id, device)
    return values[0], values[1]


@torch.no_grad()
def cache_reference(
    model: Any,
    pairs: list[Pair],
    pad_token_id: int,
    device: torch.device,
    progress_path: Path,
) -> dict[str, tuple[float, float]]:
    model.eval()
    result: dict[str, tuple[float, float]] = {}
    started = time.perf_counter()
    for index, pair in enumerate(pairs, start=1):
        chosen, rejected = pair_logps(model, pair, pad_token_id, device)
        if pair.key in result:
            raise RuntimeError(f"duplicate pair key: {pair.key}")
        result[pair.key] = (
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
) -> dict[str, Any]:
    model.eval()
    margins = []
    raw_margins = []
    for pair in pairs:
        chosen, rejected = pair_logps(model, pair, pad_token_id, device)
        chosen_value = float(chosen.detach().float().cpu())
        rejected_value = float(rejected.detach().float().cpu())
        ref_chosen, ref_rejected = reference[pair.key]
        raw_margins.append(chosen_value - rejected_value)
        margins.append((chosen_value - rejected_value) - (ref_chosen - ref_rejected))
    return {
        "pairs": len(pairs),
        "policy_preference_accuracy": sum(value > 0 for value in raw_margins) / len(margins),
        "reference_relative_accuracy": sum(value > 0 for value in margins) / len(margins),
        "mean_policy_margin": sum(raw_margins) / len(raw_margins),
        "mean_reference_relative_margin": sum(margins) / len(margins),
    }


def train(
    model: Any,
    pairs: list[Pair],
    reference: dict[str, tuple[float, float]],
    pad_token_id: int,
    device: torch.device,
    progress_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0.0)

    def scale(step: int) -> float:
        if step < WARMUP_UPDATES:
            return float(step + 1) / WARMUP_UPDATES
        return max(0.0, float(MAX_UPDATES - step) / (MAX_UPDATES - WARMUP_UPDATES))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = []
    started = time.perf_counter()
    for update in range(1, MAX_UPDATES + 1):
        losses = []
        accuracies = []
        for microbatch in range(1, GRADIENT_ACCUMULATION_STEPS + 1):
            position = (update - 1) * GRADIENT_ACCUMULATION_STEPS + microbatch - 1
            pair = pairs[order[position % len(order)]]
            chosen, rejected = pair_logps(model, pair, pad_token_id, device)
            ref_chosen, ref_rejected = reference[pair.key]
            margin = (chosen - rejected) - (ref_chosen - ref_rejected)
            loss = -F.logsigmoid(BETA * margin)
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"non-finite loss at update {update}/{microbatch}")
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()
            losses.append(float(loss.detach().float().cpu()))
            accuracies.append(float(margin.detach().float().cpu()) > 0)
            durable_json(
                progress_path,
                {
                    "status": "running",
                    "phase": "dpo_microbatch",
                    "update": update,
                    "microbatch": microbatch,
                    "task_id": pair.task_id,
                    "pair_type": pair.pair_type,
                    "loss": losses[-1],
                    "reference_relative_preferred": accuracies[-1],
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "update": update,
            "loss": sum(losses) / len(losses),
            "reference_relative_accuracy": sum(accuracies) / len(accuracies),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        trace.append(row)
        print(json.dumps({"event": "optimizer_update", **row}, sort_keys=True), flush=True)
    torch.cuda.synchronize(device)
    return trace, {
        "updates": MAX_UPDATES,
        "microbatches": MAX_UPDATES * GRADIENT_ACCUMULATION_STEPS,
        "elapsed_seconds": time.perf_counter() - started,
        "final_loss": trace[-1]["loss"],
        "schedule_sha256": sha256_text(
            "\n".join(
                pairs[order[index % len(order)]].task_id
                for index in range(MAX_UPDATES * GRADIENT_ACCUMULATION_STEPS)
            )
        ),
    }


def check_plan(
    path: Path,
    *,
    mutation_root: Path,
    brevity_root: Path,
    train_ids: list[str],
    validation_ids: list[str],
) -> tuple[dict[str, Any], str]:
    plan = load_json(path)
    expected = {
        "schema_version": SCHEMA,
        "status": "preregistered",
        "mutation_corpus": str(mutation_root.resolve()),
        "brevity_corpus": str(brevity_root.resolve()),
        "train_task_ids": train_ids,
        "validation_task_ids": validation_ids,
        "max_length": MAX_LENGTH,
        "max_updates": MAX_UPDATES,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "learning_rate": LEARNING_RATE,
        "warmup_updates": WARMUP_UPDATES,
        "beta": BETA,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "seed": SEED,
        "evaluation_labels_used": False,
        "holdout_query_labels_used": False,
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise RuntimeError(f"plan mismatch: {key}")
    return plan, sha256_file(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", type=Path, required=True)
    result.add_argument("--mutation-corpus", type=Path, required=True)
    result.add_argument("--brevity-corpus", type=Path, required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--progress-path", type=Path, required=True)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    check_model(args.model_path)
    verify_manifest(args.mutation_corpus, MUTATION_MANIFEST_SHA256)
    verify_manifest(args.brevity_corpus, BREVITY_MANIFEST_SHA256)
    if sha256_file(args.mutation_corpus / "dpo_pairs.jsonl") != MUTATION_PAIRS_SHA256:
        raise RuntimeError("mutation pairs identity mismatch")
    if sha256_file(args.mutation_corpus / "receipt.json") != MUTATION_RECEIPT_SHA256:
        raise RuntimeError("mutation receipt identity mismatch")
    if sha256_file(args.brevity_corpus / "dpo_pairs.jsonl") != BREVITY_PAIRS_SHA256:
        raise RuntimeError("brevity pairs identity mismatch")
    if sha256_file(args.brevity_corpus / "receipt.json") != BREVITY_RECEIPT_SHA256:
        raise RuntimeError("brevity receipt identity mismatch")
    mutation_receipt = load_json(args.mutation_corpus / "receipt.json")
    brevity_receipt = load_json(args.brevity_corpus / "receipt.json")
    for receipt in (mutation_receipt, brevity_receipt):
        policy = receipt.get("policy", {})
        if (
            receipt.get("status") != "complete"
            or policy.get("public_arc2_training_only") is not True
            or policy.get("forbidden_holdout_overlap") is not False
        ):
            raise RuntimeError("preference receipt label-safety contract failed")
    mutation_rows = read_rows(args.mutation_corpus, source="mutation")
    brevity_rows = read_rows(args.brevity_corpus, source="brevity")
    train_ids, validation_ids = split_task_ids(mutation_rows)
    _plan, plan_sha = check_plan(
        args.plan_path,
        mutation_root=args.mutation_corpus,
        brevity_root=args.brevity_corpus,
        train_ids=train_ids,
        validation_ids=validation_ids,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    mutation_pairs = make_pairs(tokenizer, mutation_rows, "mutation")
    brevity_pairs = make_pairs(tokenizer, brevity_rows, "brevity")
    train_set = set(train_ids)
    validation_set = set(validation_ids)
    training = [pair for pair in mutation_pairs if pair.task_id in train_set]
    training += [pair for pair in brevity_pairs if pair.task_id in train_set]
    validation = [pair for pair in mutation_pairs if pair.task_id in validation_set]
    all_pairs = training + validation
    longest = max(
        (
            len(sequence.input_ids),
            pair.task_id,
            kind,
        )
        for pair in all_pairs
        for kind, sequence in (
            ("chosen", pair.chosen),
            ("rejected", pair.rejected),
        )
    )
    preflight = {
        "status": "PASS",
        "plan_sha256": plan_sha,
        "mutation_pairs": len(mutation_pairs),
        "brevity_pairs": len(brevity_pairs),
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "task_disjoint": not bool(train_set & validation_set),
        "longest_tokens": longest[0],
        "longest_task_id": longest[1],
        "longest_kind": longest[2],
        "arc_evaluation_labels_used": False,
        "holdout_query_labels_used": False,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model, tokenizer = load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    reference = cache_reference(
        model,
        all_pairs,
        int(tokenizer.pad_token_id),
        device,
        args.progress_path,
    )
    base_validation = preference_metrics(
        model,
        validation,
        reference,
        int(tokenizer.pad_token_id),
        device,
    )

    from peft import LoraConfig, TaskType, get_peft_model

    targets = linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    enable_checkpointing(model)
    torch.cuda.reset_peak_memory_stats(device)
    trace, summary = train(
        model,
        training,
        reference,
        int(tokenizer.pad_token_id),
        device,
        args.progress_path,
    )
    validation_after = preference_metrics(
        model,
        validation,
        reference,
        int(tokenizer.pad_token_id),
        device,
    )
    peak_memory_mib = torch.cuda.max_memory_allocated(device) / 2**20

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.staging-", dir=args.output_dir.parent))
    promoted = False
    try:
        model.save_pretrained(staging / "adapter")
        tokenizer.save_pretrained(staging / "tokenizer")
        durable_json(staging / "loss.json", {"status": "complete", "trace": trace, "summary": summary})
        durable_json(
            staging / "preference_metrics.json",
            {"status": "complete", "base_validation": base_validation, "adapter_validation": validation_after},
        )
        import peft
        import transformers

        durable_json(
            staging / "training_receipt.json",
            {
                "status": "complete",
                "schema_version": SCHEMA,
                "plan_sha256": plan_sha,
                "trainer_sha256": sha256_file(Path(__file__)),
                "model_revision": PINNED_MODEL_REVISION,
                "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
                "mutation_manifest_sha256": MUTATION_MANIFEST_SHA256,
                "brevity_manifest_sha256": BREVITY_MANIFEST_SHA256,
                "train_task_ids": train_ids,
                "validation_task_ids": validation_ids,
                "training_pairs": len(training),
                "validation_pairs": len(validation),
                "hyperparameters": {
                    "max_length": MAX_LENGTH,
                    "max_updates": MAX_UPDATES,
                    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                    "learning_rate": LEARNING_RATE,
                    "warmup_updates": WARMUP_UPDATES,
                    "beta": BETA,
                    "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA,
                    "lora_dropout": LORA_DROPOUT,
                    "seed": SEED,
                },
                "lora_target_modules": targets,
                "peak_memory_mib": peak_memory_mib,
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
        staging.replace(args.output_dir)
        promoted = True
    finally:
        if not promoted:
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_promoted",
            "output_dir": str(args.output_dir),
            "updates": MAX_UPDATES,
            "validation_reference_relative_accuracy": validation_after["reference_relative_accuracy"],
        },
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(
        json.dumps(
            {
                "event": "complete",
                "output_dir": str(args.output_dir),
                "validation": validation_after,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
