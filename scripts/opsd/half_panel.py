"""Frozen C1e half-panel host check; labels are used only to decide the authorized stop."""
import json
from pathlib import Path

from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.compare import paired, score_records, score_run
from scripts.opsd.hinted_dataset import lengths

HALF_OUTPUTS = 86
STOP_DELTA = -5
CAP = 102400


def damage_again(prior_lost, candidate):
    """Unobserved prior losses stay unknown; only completed pairs establish recovery."""
    prior = {tuple(k) for k in prior_lost}
    return {"prior_lost_count": len(prior),
            "persistent_lost": [list(k) for k in sorted(prior & candidate.keys()) if not candidate[k]["correct"]],
            "recovered": [list(k) for k in sorted(prior & candidate.keys()) if candidate[k]["correct"]],
            "unobserved": [list(k) for k in sorted(prior - candidate.keys())]}


def checkpoint(records, submission_path, base_run, challenges_path, solutions_path, snapshot_dir,
               adapter_sha256, *, stop_at_half=False, candidate_label="C1e"):
    """Freeze exactly the first 86 terminal records; retry a submission mid-write."""
    if len(records) < HALF_OUTPUTS:
        return None
    try:
        submission = read_json(submission_path)
    except json.JSONDecodeError:
        return None
    tasks, solutions = read_json(challenges_path), read_json(solutions_path)
    if set(tasks) != set(solutions) or any(len(t["test"]) != len(solutions[k]) for k, t in tasks.items()):
        raise ValueError("Half-panel scoring solution coverage mismatch")
    frozen = records[:HALF_OUTPUTS]
    base, base_status = score_run(base_run, tasks, solutions, CAP)
    candidate, candidate_status = score_records(frozen, submission, tasks, solutions, CAP)
    result = paired(base, candidate)
    snapshot = Path(snapshot_dir)
    snapshot.mkdir()
    with (snapshot / "records.jsonl").open("x") as out:
        out.write("".join(json.dumps(r) + "\n" for r in frozen))
    write_json(snapshot / "submission.json", submission)
    shared = set(base) & set(candidate)
    known = [r["raw_tokens"] for r in candidate.values()]
    return {"created_ct": now(), "cap": CAP, "expected_tasks": len(tasks),
            "expected_outputs": sum(len(t["test"]) for t in tasks.values()),
            "records": len(frozen), "observed_records_at_checkpoint": len(records),
            "known_completions": len(candidate),
            "api_errors_or_unknown_tokens": len(candidate_status["errors_or_unknown_tokens"]),
            "completion_lengths": lengths(known), "paired": result,
            "paired_completion_lengths": {"arm_e": lengths([base[k]["raw_tokens"] for k in shared]),
                                          candidate_label: lengths([candidate[k]["raw_tokens"] for k in shared])},
            "stop_delta": STOP_DELTA, "stop_at_half": stop_at_half,
            "stop_requested": stop_at_half or result["paired_new_solves"] <= STOP_DELTA,
            "base_completeness": base_status, "candidate_completeness": candidate_status,
            "adapter_sha256": adapter_sha256,
            "snapshot_files_sha256": {name: file_hash(snapshot / name) for name in ("records.jsonl", "submission.json")},
            "reference_files_sha256": {name: file_hash(Path(base_run) / name) for name in ("records.jsonl", "submission.json")},
            "challenges_sha256": file_hash(challenges_path), "solutions_sha256": file_hash(solutions_path),
            "scope": "First 86 terminal records in completion order; shared known-usage outputs only. "
                     "Partial, completion-selected results determine the requested stop, never adapter selection."}
