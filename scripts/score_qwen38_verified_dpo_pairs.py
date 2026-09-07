#!/usr/bin/env python3
"""Score every verified public DPO pair under the frozen Qwen3.8 BF16 base."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

import torch

from train_qwen38_verified_dpo_lora import (
    BREVITY_MANIFEST_SHA256,
    BREVITY_PAIRS_SHA256,
    BREVITY_RECEIPT_SHA256,
    MUTATION_MANIFEST_SHA256,
    MUTATION_PAIRS_SHA256,
    MUTATION_RECEIPT_SHA256,
    make_pairs,
    pair_logps,
    read_rows,
    verify_manifest,
)
from train_qwen38_verified_teacher_mix_lora import (
    PINNED_MODEL_MARKER_SHA256,
    PINNED_MODEL_REVISION,
    check_model,
    durable_json,
    load_model,
    sha256_file,
)


SCHEMA = "qwen38-verified-public-dpo-base-pair-score-v1"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw = [float(row["summed_logp_margin"]) for row in rows]
    normalized = [float(row["mean_token_logp_margin"]) for row in rows]
    return {
        "pairs": len(rows),
        "summed_preference_accuracy": sum(value > 0 for value in raw) / len(raw),
        "mean_summed_margin": statistics.fmean(raw),
        "median_summed_margin": statistics.median(raw),
        "summed_margin_p10": percentile(raw, 0.10),
        "summed_margin_p25": percentile(raw, 0.25),
        "summed_margin_nonpositive": sum(value <= 0 for value in raw),
        "summed_margin_le_1": sum(value <= 1 for value in raw),
        "summed_margin_le_2": sum(value <= 2 for value in raw),
        "mean_token_preference_accuracy": (
            sum(value > 0 for value in normalized) / len(normalized)
        ),
        "mean_mean_token_margin": statistics.fmean(normalized),
        "median_mean_token_margin": statistics.median(normalized),
        "mean_token_margin_nonpositive": sum(value <= 0 for value in normalized),
    }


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


def check_corpus(root: Path, *, source: str) -> list[dict[str, Any]]:
    expected = {
        "mutation": (
            MUTATION_MANIFEST_SHA256,
            MUTATION_PAIRS_SHA256,
            MUTATION_RECEIPT_SHA256,
        ),
        "brevity": (
            BREVITY_MANIFEST_SHA256,
            BREVITY_PAIRS_SHA256,
            BREVITY_RECEIPT_SHA256,
        ),
    }[source]
    verify_manifest(root, expected[0])
    if sha256_file(root / "dpo_pairs.jsonl") != expected[1]:
        raise RuntimeError(f"{source} pair hash mismatch")
    if sha256_file(root / "receipt.json") != expected[2]:
        raise RuntimeError(f"{source} receipt hash mismatch")
    receipt = json.loads((root / "receipt.json").read_text())
    policy = receipt.get("policy", {})
    if (
        receipt.get("status") != "complete"
        or policy.get("public_arc2_training_only") is not True
        or policy.get("forbidden_holdout_overlap") is not False
    ):
        raise RuntimeError(f"{source} corpus label-safety contract failed")
    return read_rows(root, source=source)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    check_model(args.model_path)
    plan = json.loads(args.plan_path.read_text())
    expected_plan = {
        "schema_version": SCHEMA,
        "status": "preregistered",
        "model_revision": PINNED_MODEL_REVISION,
        "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
        "mutation_manifest_sha256": MUTATION_MANIFEST_SHA256,
        "brevity_manifest_sha256": BREVITY_MANIFEST_SHA256,
        "mutation_pairs": 65,
        "brevity_pairs": 7,
        "public_arc2_training_only": True,
        "evaluation_labels_used": False,
        "holdout_query_labels_used": False,
        "score_summed_logp": True,
        "score_mean_token_logp": True,
    }
    for key, value in expected_plan.items():
        if plan.get(key) != value:
            raise RuntimeError(f"plan mismatch: {key}")

    mutation_rows = check_corpus(args.mutation_corpus, source="mutation")
    brevity_rows = check_corpus(args.brevity_corpus, source="brevity")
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
    pairs = mutation_pairs + brevity_pairs
    longest = max(
        (
            len(sequence.input_ids),
            pair.task_id,
            pair.source,
            kind,
        )
        for pair in pairs
        for kind, sequence in (("chosen", pair.chosen), ("rejected", pair.rejected))
    )
    preflight = {
        "status": "PASS",
        "schema_version": SCHEMA,
        "plan_sha256": sha256_file(args.plan_path),
        "pairs": len(pairs),
        "mutation_pairs": len(mutation_pairs),
        "brevity_pairs": len(brevity_pairs),
        "longest_tokens": longest[0],
        "longest_task_id": longest[1],
        "longest_source": longest[2],
        "longest_kind": longest[3],
        "public_arc2_training_only": True,
        "evaluation_labels_used": False,
        "holdout_query_labels_used": False,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    device = torch.device("cuda")
    model, tokenizer = load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    model.eval()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with torch.no_grad():
        for index, pair in enumerate(pairs, start=1):
            chosen, rejected = pair_logps(
                model, pair, int(tokenizer.pad_token_id), device
            )
            chosen_value = float(chosen.detach().float().cpu())
            rejected_value = float(rejected.detach().float().cpu())
            chosen_tokens = len(pair.chosen.input_ids) - pair.chosen.prompt_tokens
            rejected_tokens = len(pair.rejected.input_ids) - pair.rejected.prompt_tokens
            row = {
                "task_id": pair.task_id,
                "source": pair.source,
                "pair_type": pair.pair_type,
                "chosen_completion_tokens": chosen_tokens,
                "rejected_completion_tokens": rejected_tokens,
                "completion_token_savings": rejected_tokens - chosen_tokens,
                "chosen_summed_logp": chosen_value,
                "rejected_summed_logp": rejected_value,
                "summed_logp_margin": chosen_value - rejected_value,
                "chosen_mean_token_logp": chosen_value / chosen_tokens,
                "rejected_mean_token_logp": rejected_value / rejected_tokens,
                "mean_token_logp_margin": (
                    chosen_value / chosen_tokens - rejected_value / rejected_tokens
                ),
            }
            rows.append(row)
            durable_json(
                args.progress_path,
                {
                    "status": "running",
                    "phase": "base_pair_scoring",
                    "pair": index,
                    "pairs_total": len(pairs),
                    "task_id": pair.task_id,
                    "source": pair.source,
                    "summed_logp_margin": row["summed_logp_margin"],
                    "mean_token_logp_margin": row["mean_token_logp_margin"],
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            print(json.dumps({"event": "pair_scored", **row}, sort_keys=True), flush=True)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source"])].append(row)
    summary = {
        "status": "complete",
        "schema_version": SCHEMA,
        "all": summarize(rows),
        "by_source": {source: summarize(source_rows) for source, source_rows in by_source.items()},
        "hard_mutation_task_ids_summed_nonpositive": sorted(
            row["task_id"]
            for row in rows
            if row["source"] == "mutation" and row["summed_logp_margin"] <= 0
        ),
        "hard_mutation_task_ids_summed_le_2": sorted(
            row["task_id"]
            for row in rows
            if row["source"] == "mutation" and row["summed_logp_margin"] <= 2
        ),
        "hard_mutation_task_ids_mean_token_nonpositive": sorted(
            row["task_id"]
            for row in rows
            if row["source"] == "mutation" and row["mean_token_logp_margin"] <= 0
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}.staging-", dir=args.output_dir.parent)
    )
    durable_json(staging / "pair_scores.json", {"status": "complete", "pairs": rows})
    durable_json(staging / "summary.json", summary)
    durable_json(
        staging / "receipt.json",
        {
            "status": "complete",
            "schema_version": SCHEMA,
            "plan_sha256": sha256_file(args.plan_path),
            "scorer_sha256": sha256_file(Path(__file__)),
            "model_revision": PINNED_MODEL_REVISION,
            "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
            "mutation_manifest_sha256": MUTATION_MANIFEST_SHA256,
            "brevity_manifest_sha256": BREVITY_MANIFEST_SHA256,
            "label_safety": {
                "public_arc2_training_only": True,
                "evaluation_labels_used": False,
                "holdout_query_labels_used": False,
                "evaluation_time_adaptation": False,
            },
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
        },
    )
    staging.replace(args.output_dir)
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_promoted",
            "output_dir": str(args.output_dir),
            "pairs": len(rows),
            "elapsed_seconds": summary["elapsed_seconds"],
        },
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(json.dumps({"event": "complete", "summary": summary}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
