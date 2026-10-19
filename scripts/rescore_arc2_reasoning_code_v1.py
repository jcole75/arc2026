#!/usr/bin/env python3
"""Strictly extract and rescore final code from saved reasoning completions.

This is a post-hoc parser correction only. It never calls a model and never
changes a candidate program. The raw completion and every extraction decision
remain in the output ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any


FENCED_BLOCK = re.compile(
    r"```(?P<language>[A-Za-z0-9_+.-]*)[ \t]*\r?\n(?P<body>.*?)```",
    re.DOTALL,
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def extract_final_code(content: str) -> tuple[str, str]:
    """Return one final-answer program using conservative response structure."""
    if "</think>" in content:
        suffix = content.rsplit("</think>", 1)[1].strip()
        if suffix:
            matches = list(FENCED_BLOCK.finditer(suffix))
            if len(matches) == 1 and "def transform" in matches[0].group("body"):
                return matches[0].group("body").strip(), "post_think_single_fence"
            return suffix, "post_think_suffix"

    matches = [
        match
        for match in FENCED_BLOCK.finditer(content)
        if "def transform" in match.group("body")
        and match.group("language").lower() in {"", "py", "python", "python3"}
    ]
    if len(matches) == 1:
        return matches[0].group("body").strip(), "single_transform_fence"

    positions = [match.start() for match in re.finditer(r"(?m)^def transform\s*\(", content)]
    if len(positions) == 1:
        return content[positions[0] :].strip(), "single_transform_suffix"
    return content, "no_unique_final_code"


def verify_candidate(
    verifier_python: Path,
    verifier: Path,
    verifier_args: list[str],
    code: str,
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(verifier_python), str(verifier), *verifier_args],
        input=json.dumps({"code": code, "train": train, "test": test}),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"verifier failed rc={completed.returncode}: "
            f"{completed.stdout} {completed.stderr}"
        )
    result = json.loads(completed.stdout)
    if result.get("infrastructure_error"):
        raise RuntimeError(f"verifier infrastructure error: {result['infrastructure_error']}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    parser.add_argument("--runtime-manifest-sha256", required=True)
    parser.add_argument("--verifier-library-sha256", required=True)
    parser.add_argument("--sandbox-library-sha256", required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    screen = root / "screen"
    challenges = json.loads((root / "masked_challenges.json").read_text())
    solutions = json.loads((root / "heldout_training_solutions.json").read_text())
    attempts = [
        json.loads(line)
        for line in (screen / "generation_attempts.jsonl").read_text().splitlines()
        if line.strip()
    ]
    verifier = root / "code" / "verify_arc2_direct_candidate_v1.py"
    verifier_args = [
        "--executor-runtime-manifest",
        str(args.runtime_manifest),
        "--expected-runtime-manifest-sha256",
        args.runtime_manifest_sha256,
        "--expected-verifier-sha256",
        args.verifier_library_sha256,
        "--expected-sandbox-sha256",
        args.sandbox_library_sha256,
        "--timeout",
        "2",
        "--memory-mb",
        "2048",
    ]

    rows: list[dict[str, Any]] = []
    for attempt in attempts:
        task_id = str(attempt["task_id"])
        code, extraction = extract_final_code(str(attempt["completion"]))
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(
                challenge["test"], solutions[task_id], strict=True
            )
        ]
        verification = verify_candidate(
            args.verifier_python,
            verifier,
            verifier_args,
            code,
            challenge["train"],
            test,
        )
        rows.append(
            {
                "task_id": task_id,
                "sample_index": int(attempt["sample_index"]),
                "finish_reason": attempt.get("finish_reason"),
                "usage": attempt.get("usage") or {},
                "request_seconds": attempt.get("request_seconds"),
                "raw_completion_sha256": attempt["completion_sha256"],
                "raw_completion_chars": len(str(attempt["completion"])),
                "extraction": extraction,
                "extracted_code_sha256": sha256_text(code),
                "extracted_code_chars": len(code),
                "verification": verification,
            }
        )

    with (screen / "reasoning_extracted_scored_attempts.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")

    result = {
        "schema": "arc2-reasoning-code-posthoc-rescore-v1",
        "status": "COMPLETE",
        "task_count": len(rows),
        "raw_generation_reused": True,
        "new_model_calls": 0,
        "extraction_counts": {
            mode: sum(row["extraction"] == mode for row in rows)
            for mode in sorted({row["extraction"] for row in rows})
        },
        "finish_reason_counts": {
            reason: sum(row["finish_reason"] == reason for row in rows)
            for reason in sorted({str(row["finish_reason"]) for row in rows})
        },
        "syntax_ok": sum(bool(row["verification"]["syntax_ok"]) for row in rows),
        "contract_ok": sum(bool(row["verification"]["contract_ok"]) for row in rows),
        "execution_ok": sum(bool(row["verification"]["execution_ok"]) for row in rows),
        "any_visible_training_pair_pass": sum(
            any(row["verification"].get("train_pair_exact") or []) for row in rows
        ),
        "all_visible_training_pairs_pass": sum(
            bool(row["verification"]["demo_exact"]) for row in rows
        ),
        "heldout_training_pass": sum(
            any(row["verification"]["test_query_exact"]) for row in rows
        ),
        "all_training_pairs_pass": sum(
            bool(row["verification"]["solved"]) for row in rows
        ),
        "rows": rows,
    }
    (root / "RESULT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Reasoning direct-code screen: corrected extraction",
        "",
        f"Strictly rescored {len(rows)} saved responses with no new model calls.",
        "",
        f"- Finish reasons: `{result['finish_reason_counts']}`",
        f"- Extraction modes: `{result['extraction_counts']}`",
        f"- Syntax / contract / execution: {result['syntax_ok']} / "
        f"{result['contract_ok']} / {result['execution_ok']}",
        f"- Passed any visible training pair: {result['any_visible_training_pair_pass']}/{len(rows)}",
        f"- Passed every visible training pair: {result['all_visible_training_pairs_pass']}/{len(rows)}",
        f"- Passed held-out training pair: {result['heldout_training_pass']}/{len(rows)}",
        f"- Passed all visible and held-out training pairs: {result['all_training_pairs_pass']}/{len(rows)}",
        "",
        "This corrects the original scorer, which treated inline reasoning plus code as raw Python. "
        "The extraction is structural only and does not edit candidate code.",
        "",
    ]
    (root / "RESULT.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
