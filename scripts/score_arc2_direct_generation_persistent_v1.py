#!/usr/bin/env python3
"""Score a completed direct-code generation with one pinned verifier process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_transformer_code  # noqa: E402
import verify_transformer_code_dataset_v2  # noqa: E402
from verify_transformer_code_dataset_v2 import _runtime_identity  # noqa: E402

from run_arc2_direct_code_screen_v1 import (  # noqa: E402
    SCHEMA_VERSION,
    atomic_json,
    exact_outer_fence_strip,
    score_lane,
    sha256_file,
    sha256_text,
)
import verify_arc2_direct_candidate_v1 as candidate_verifier  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--candidate-timeout", type=float, default=2.0)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    generation_root = args.generation_root.resolve()
    marker = json.loads((generation_root / "GENERATION_COMPLETE").read_text())
    if marker.get("solutions_opened_during_generation") is not False:
        raise RuntimeError("generation did not preserve solution deferral")
    plan = json.loads((generation_root / "generation_plan.json").read_text())
    if plan.get("solution_path_not_opened") is not True:
        raise RuntimeError("generation plan did not forbid solution access")
    if sha256_file(args.challenges) != plan["challenge_sha256"]:
        raise RuntimeError("challenge hash drift")
    attempts = load_jsonl(generation_root / "generation_attempts.jsonl")
    expected_attempts = len(plan["task_ids"]) * int(plan["samples_per_task"])
    if len(attempts) != expected_attempts or marker.get("attempts") != expected_attempts:
        raise RuntimeError("generation attempt count drift")

    candidate_verifier.require_hash(
        args.executor_runtime_manifest,
        args.expected_runtime_manifest_sha256,
        "runtime_manifest",
    )
    candidate_verifier.require_hash(
        Path(verify_transformer_code_dataset_v2.__file__).resolve(),
        args.expected_verifier_sha256,
        "verifier",
    )
    candidate_verifier.require_hash(
        Path(verify_transformer_code.__file__).resolve(),
        args.expected_sandbox_sha256,
        "sandbox",
    )
    runtime = _runtime_identity(args.executor_runtime_manifest.resolve())

    # Label-bearing access begins here, after the generation marker and all
    # expected responses have been validated.
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    args.output_dir.mkdir(parents=True)
    scored: list[dict[str, Any]] = []
    started = time.time()
    for index, row in enumerate(attempts):
        task_id = str(row["task_id"])
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(challenge["test"], solutions[task_id], strict=True)
        ]
        raw_code = str(row["completion"])
        normalized_code, reason = exact_outer_fence_strip(raw_code)
        raw = candidate_verifier.verify(
            {"code": raw_code, "train": challenge["train"], "test": test},
            args.candidate_timeout,
            args.candidate_memory_mb,
        )
        normalized = candidate_verifier.verify(
            {"code": normalized_code, "train": challenge["train"], "test": test},
            args.candidate_timeout,
            args.candidate_memory_mb,
        )
        scored.append(
            {
                **row,
                "raw": {"code_sha256": sha256_text(raw_code), "verification": raw},
                "normalization": {
                    "applied": reason == "outer_fence_removed",
                    "reason": reason,
                    "normalized_code_sha256": sha256_text(normalized_code),
                },
                "normalized": {
                    "code_sha256": sha256_text(normalized_code),
                    "verification": normalized,
                },
            }
        )
        if (index + 1) % 16 == 0 or index + 1 == len(attempts):
            with (args.output_dir / "scored_attempts.partial.jsonl").open("w") as handle:
                for item in scored:
                    handle.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
            atomic_json(
                args.output_dir / "progress.json",
                {
                    "scored": index + 1,
                    "total": len(attempts),
                    "wall_seconds": time.time() - started,
                },
            )
            print(f"[persistent-score] {index + 1}/{len(attempts)}", flush=True)

    scored_path = args.output_dir / "scored_attempts.jsonl"
    (args.output_dir / "scored_attempts.partial.jsonl").replace(scored_path)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "scoring_mode": "single_persistent_pinned_verifier_process",
        "model": plan["model"],
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "verifier_sha256": args.expected_verifier_sha256,
        "executor_runtime_manifest_sha256": args.expected_runtime_manifest_sha256,
        "runtime": {
            "python_version": runtime["python_version"],
            "numpy_version": runtime["numpy_version"],
            "per_call_timeout_clock": "process_cpu",
        },
        "task_ids": plan["task_ids"],
        "attempts": len(scored),
        "raw": score_lane(scored, "raw", int(plan["samples_per_task"])),
        "normalized": score_lane(scored, "normalized", int(plan["samples_per_task"])),
        "generation": {
            "wall_seconds": marker["wall_seconds"],
            "completion_tokens": sum(
                int((row.get("usage") or {}).get("completion_tokens") or 0)
                for row in attempts
            ),
            "request_errors": 0,
            "solutions_opened_during_generation": False,
        },
        "scoring": {"wall_seconds": time.time() - started},
        "label_safety": {
            "generation_input": "challenge_only",
            "solutions_opened_after_generation_complete": True,
            "test_outputs_sent_to_model": False,
            "scoring": "host_side_pinned_executor",
        },
    }
    summary["generation"]["completion_tokens_per_second"] = (
        summary["generation"]["completion_tokens"] / summary["generation"]["wall_seconds"]
    )
    atomic_json(args.output_dir / "summary.json", summary)
    (args.output_dir / "COMPLETE").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "summary_sha256": sha256_file(args.output_dir / "summary.json"),
                "finished_unix": time.time(),
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
