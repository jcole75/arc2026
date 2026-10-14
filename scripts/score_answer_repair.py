#!/usr/bin/env python3
"""Offline host grading of C17 low + EOS repair vs arm (e); no requests to models.

Primary costs are observed completion tokens (the requested ~12M reference).
Also report prompt/total tokens and the established 102400-token arm-e cap.
Original parsed flags prevent [[0]] placeholders from counting as predictions.
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def read_json(path):
    return json.loads(Path(path).read_text())


def records(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            k = (row["task"], row["test_index"])
            if row.get("attempt") != 1 or k in result:
                raise ValueError("C17 expects one attempt-1 record per output")
            result[k] = row
    return result


def tokens(rows, field="usage", token="completion_tokens", cap=None):
    values = [(row.get(field) or {}).get(token, 0) or 0 for row in rows.values()]
    return sum(min(v, cap) if cap is not None else v for v in values)


def metrics(correct, completion_tokens, denominator):
    solves = len(correct)
    return {
        "correct_outputs": solves,
        "outputs": denominator,
        "accuracy": solves / denominator,
        "completion_tokens": completion_tokens,
        "completion_tokens_per_solve": completion_tokens / solves if solves else None,
        "solves_per_million_completion_tokens": solves * 1_000_000 / completion_tokens if completion_tokens else None,
    }


def validate_repaired_candidates(low, low_sub, repaired, repaired_sub, solutions):
    recovered, recovered_correct = set(), set()
    for k, original in low.items():
        r = repaired[k]
        if any(r.get(field) != value for field, value in original.items()):
            raise ValueError("Repair changed original record fields: " + str(k))
        is_eligible = original.get("finish") == "stop" and original.get("parsed") is False
        expected_grid = low_sub[k[0]][k[1]]["attempt_1"]
        if r.get("repair_parsed"):
            if not is_eligible or r.get("repair_grid") is None or r.get("repair_finish") is None:
                raise ValueError("Repair grid has no eligible returned request: " + str(k))
            recovered.add(k)
            expected_grid = r["repair_grid"]
            if expected_grid == solutions[k[0]][k[1]]:
                recovered_correct.add(k)
        if repaired_sub[k[0]][k[1]]["attempt_1"] != expected_grid:
            raise ValueError("Repaired attempt_1 does not match the recorded candidate")
        if repaired_sub[k[0]][k[1]].get("attempt_2") != low_sub[k[0]][k[1]].get("attempt_2"):
            raise ValueError("Repair changed attempt_2")
    return recovered, recovered_correct


def score(
    low_run,
    reference_run,
    challenges_path,
    solutions_path,
    *,
    baseline_only=False,
    expected_outputs=172,
    expected_reference_correct=61,
):
    low_run, reference_run = Path(low_run), Path(reference_run)
    challenges, solutions = read_json(challenges_path), read_json(solutions_path)
    if not set(challenges).issubset(solutions) or any(
        len(t["test"]) != len(solutions[k]) for k, t in challenges.items()
    ):
        raise ValueError("Solution membership/test counts mismatch")
    panel = {(t, j) for t, task in challenges.items() for j in range(len(task["test"]))}
    if len(panel) != expected_outputs:
        raise ValueError("Output denominator changed")
    low = records(low_run / "records.jsonl")
    reference = records(reference_run / "records.jsonl")
    if set(low) != panel or set(reference) != panel:
        raise ValueError("Original low/reference records do not cover the identical panel")
    low_sub, reference_sub = read_json(low_run / "submission.json"), read_json(reference_run / "submission.json")

    def correct(rows, sub, cap=None):
        return {
            k
            for k, r in rows.items()
            if r.get("finish") == "stop"
            and r.get("parsed") is True
            and (cap is None or (r.get("usage") or {}).get("completion_tokens", cap + 1) <= cap)
            and sub[k[0]][k[1]]["attempt_1"] == solutions[k[0]][k[1]]
        }

    low_correct, reference_correct = correct(low, low_sub), correct(reference, reference_sub)
    if expected_reference_correct is not None and len(reference_correct) != expected_reference_correct:
        raise ValueError("Arm-e score changed; inspect provenance before comparison")
    low_tokens, reference_tokens = tokens(low), tokens(reference)
    result = {
        "schema": "arc2-answer-repair-c17-v1",
        "created_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
        "tasks": len(challenges),
        "outputs": len(panel),
        "baseline_only": baseline_only,
        "low_original": {
            **metrics(low_correct, low_tokens, len(panel)),
            "parsed_outputs": sum(r.get("parsed") is True for r in low.values()),
            "eligible_eos_no_grid": sum(r.get("finish") == "stop" and r.get("parsed") is False for r in low.values()),
            "prompt_tokens": tokens(low, token="prompt_tokens"),
            "total_tokens": tokens(low, token="total_tokens"),
        },
        "reference_arm_e": {
            **metrics(reference_correct, reference_tokens, len(panel)),
            "prompt_tokens": tokens(reference, token="prompt_tokens"),
            "total_tokens": tokens(reference, token="total_tokens"),
        },
        "reference_arm_e_production_cap": {
            **metrics(correct(reference, reference_sub, 102400), tokens(reference, cap=102400), len(panel)),
            "cap": 102400,
        },
        "original_union_with_arm_e": len(low_correct | reference_correct),
        "original_low_unique_vs_arm_e": len(low_correct - reference_correct),
        "cost_semantics": "Observed completion tokens; prompt and total tokens reported separately. "
        "No extrapolated solves. Unknown interrupted generation costs are excluded and flagged.",
    }
    paths = [
        Path(challenges_path),
        Path(solutions_path),
        low_run / "records.jsonl",
        low_run / "submission.json",
        reference_run / "records.jsonl",
        reference_run / "submission.json",
        Path(__file__),
    ]
    if not baseline_only:
        repaired = records(low_run / "records_repaired.jsonl")
        repaired_sub = read_json(low_run / "submission_repaired.json")
        summary = read_json(low_run / "repair_summary.json")
        if set(repaired) != panel:
            raise ValueError("Repaired records do not cover the original panel")
        recovered, recovered_correct = validate_repaired_candidates(low, low_sub, repaired, repaired_sub, solutions)
        total_correct = low_correct | recovered_correct
        repair_tokens = tokens(repaired, field="repair_usage")
        combined = low_tokens + repair_tokens
        if (
            summary["recovered_answers"] != len(recovered)
            or summary["repair_tokens"]["completion_tokens"] != repair_tokens
        ):
            raise ValueError("Repair summary disagrees with records")
        result.update(
            repair={
                "complete": summary["complete"],
                "requests_launched": summary["requests_launched"],
                "responses_received": summary["responses_received"],
                "errors": summary["errors"],
                "unreturned_requests": summary["unreturned_requests"],
                "recovered_answers": len(recovered),
                "recovered_correct": len(recovered_correct),
                "recovered_precision": len(recovered_correct) / len(recovered) if recovered else None,
                "completion_tokens": repair_tokens,
                "prompt_tokens": tokens(repaired, "repair_usage", "prompt_tokens"),
                "total_tokens": tokens(repaired, "repair_usage", "total_tokens"),
                "completion_tokens_per_recovered_solve": repair_tokens / len(recovered_correct)
                if recovered_correct
                else None,
            },
            low_repaired={
                **metrics(total_correct, combined, len(panel)),
                "parsed_outputs": result["low_original"]["parsed_outputs"] + len(recovered),
                "tokens_per_solve_ratio_vs_arm_e": (combined / len(total_correct))
                / (reference_tokens / len(reference_correct))
                if total_correct and reference_correct
                else None,
            },
            union_with_arm_e={
                **metrics(total_correct | reference_correct, combined + reference_tokens, len(panel)),
                "original_union": len(low_correct | reference_correct),
                "repair_new_vs_original_union": len(recovered_correct - (low_correct | reference_correct)),
                "low_unique_vs_arm_e": len(total_correct - reference_correct),
                "overlap": len(total_correct & reference_correct),
            },
            output_keys={
                "original_low_correct": sorted(low_correct),
                "recovered": sorted(recovered),
                "recovered_correct": sorted(recovered_correct),
                "arm_e_correct": sorted(reference_correct),
                "low_unique_vs_arm_e": sorted(total_correct - reference_correct),
            },
        )
        paths += [
            low_run / n
            for n in (
                "records_repaired.jsonl",
                "submission_repaired.json",
                "repair_summary.json",
                "repair_manifest.json",
            )
        ]
    result["sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--low-run", required=True)
    ap.add_argument("--reference-run", required=True)
    ap.add_argument("--challenges", default="data/arc-agi-2_evaluation_challenges.json")
    ap.add_argument("--solutions", default="data/arc-agi-2_evaluation_solutions.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--expected-outputs", type=int, default=172)
    ap.add_argument("--expected-reference-correct", type=int, default=61)
    args = ap.parse_args()
    result = score(
        args.low_run,
        args.reference_run,
        args.challenges,
        args.solutions,
        baseline_only=args.baseline_only,
        expected_outputs=args.expected_outputs,
        expected_reference_correct=args.expected_reference_correct,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("sha256", "output_keys")}))


if __name__ == "__main__":
    main()
