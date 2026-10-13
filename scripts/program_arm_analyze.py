#!/usr/bin/env python3
"""Workstation-only scoring of C13/C16 program-arm snapshots against eval120 and arm (e)."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


try:
    from .program_arm import policy_fields, valid_grid
except ImportError:
    from program_arm import policy_fields, valid_grid


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/media/jcole75/8T/arc2026-runs/opsd_c1f_h100_20261012/h100_run/reference_arm_e")


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def latest_records(rows):
    latest = {}
    for row in rows:
        if row.get("attempt", 1) != 1:
            raise ValueError("Expected attempt 1 only; candidates occupy policy slots")
        key = (row["task"], row["test_index"])
        previous = latest.get(key)
        if previous and len(row.get("rounds", [])) < len(previous.get("rounds", [])):
            raise ValueError(f"Non-monotonic cumulative snapshot: {key}")
        latest[key] = row
    return latest


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def distribution(values):
    values = sorted(values)
    return {
        "n": len(values),
        "sum": sum(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p90": values[min(len(values) - 1, int(0.9 * len(values)))] if values else None,
    }


def rounds_of(record):
    return record.get("rounds") or ([{"round": 1, **record}] if record.get("usage") else [])


def pixel_accuracy(grid, expected):
    if not valid_grid(grid):
        return 0.0
    correct = sum(
        grid[r][c] == value
        for r, row in enumerate(expected)
        for c, value in enumerate(row)
        if r < len(grid) and c < len(grid[0])
    )
    return correct / max(len(grid) * len(grid[0]), len(expected) * len(expected[0]))


def candidate_grids(record):
    policy = policy_fields(record)
    for key in ("attempt_1", "attempt_2"):
        if key in record and record[key] != policy[key]:
            raise ValueError(f"Stored policy disagrees with candidate fields: {key}")
    return {
        **{letter: record.get("candidate_" + letter.lower()) for letter in ("A", "B", "C", "D")},
        "attempt_1": policy["attempt_1"],
        "attempt_2": policy["attempt_2"],
    }


def base_output(record, submission, key, solutions, cap):
    tokens = (record.get("usage") or {}).get("completion_tokens")
    grid = (submission.get(key[0], [{}] * (key[1] + 1))[key[1]]).get("attempt_1")
    eligible = (
        record.get("parsed") is True
        and record.get("finish") == "stop"
        and not record.get("error")
        and not record.get("skipped")
        and type(tokens) is int
        and tokens >= 0
    )
    exact = valid_grid(grid) and grid == solutions[key[0]][key[1]]
    return {
        "grid": grid,
        "correct": bool(eligible and tokens <= cap and exact),
        "raw_correct": bool(eligible and exact),
        "raw_tokens": tokens,
        "capped_tokens": min(tokens, cap) if type(tokens) is int and tokens >= 0 else None,
        "over_cap": bool(type(tokens) is int and tokens > cap),
        "eligible": bool(eligible),
    }


def cohort(keys, records, base, solutions):
    rows, names = {}, ["A", "B", "C", "D", "attempt_1", "attempt_2", "candidate_union", "policy_top2"]
    for key in keys:
        record = records.get(key, {})
        grids = candidate_grids(record)
        expected = solutions[key[0]][key[1]]
        exact = {name: valid_grid(grid) and grid == expected for name, grid in grids.items()}
        exact["candidate_union"] = any(exact[n] for n in ("A", "B", "C", "D"))
        exact["policy_top2"] = exact["attempt_1"] or exact["attempt_2"]
        rows[key] = {"grids": grids, "exact": exact, "expected": expected}
    result = {"outputs": len(keys), "tasks": len({k[0] for k in keys}), "candidates": {}}
    for name in names:
        new, lost = [], []
        task_scores = defaultdict(list)
        for key, row in rows.items():
            correct, baseline = row["exact"][name], base.get(key, {}).get("correct", False)
            task_scores[key[0]].append(int(correct))
            if correct and not baseline:
                new.append(list(key))
            if baseline and not correct:
                lost.append(list(key))
        count = sum(r["exact"][name] for r in rows.values())
        available = (
            sum(valid_grid(r["grids"].get(name)) for r in rows.values())
            if name in names[:6]
            else sum(
                any(
                    valid_grid(r["grids"][n])
                    for n in (("A", "B", "C", "D") if name == "candidate_union" else ("attempt_1", "attempt_2"))
                )
                for r in rows.values()
            )
        )
        result["candidates"][name] = {
            "available": available,
            "correct": count,
            "accuracy": ratio(count, len(keys)),
            "precision_when_available": ratio(count, available),
            "task_macro": statistics.mean(statistics.mean(v) for v in task_scores.values()) if task_scores else None,
            "mean_pixel_accuracy": statistics.mean(
                pixel_accuracy(r["grids"][name], r["expected"]) for r in rows.values()
            )
            if rows and name in names[:6]
            else None,
            "new": len(new),
            "lost": len(lost),
            "net": len(new) - len(lost),
            "new_outputs": new,
            "lost_outputs": lost,
            "paired_with_base_top2": sum(
                r["exact"][name] or base.get(k, {}).get("correct", False) for k, r in rows.items()
            ),
        }
    b_rows = [base[k] for k in keys if k in base]
    result["base"] = {
        "records": len(b_rows),
        "correct": sum(r["correct"] for r in b_rows),
        "raw_correct": sum(r["raw_correct"] for r in b_rows),
        "over_cap": sum(r["over_cap"] for r in b_rows),
        "capped_completion_tokens": sum(r["capped_tokens"] or 0 for r in b_rows),
        "raw_completion_tokens": sum(r["raw_tokens"] or 0 for r in b_rows),
        "unknown_usage_records": sum(type(r["raw_tokens"]) is not int for r in b_rows),
        "ineligible_records": sum(not r["eligible"] for r in b_rows),
    }
    tokens = sum(
        (r.get("usage") or {}).get("completion_tokens", 0) or 0 for k in keys for r in rounds_of(records.get(k, {}))
    )
    result["returned_completion_tokens"] = tokens
    result["token_ratio_to_base_capped"] = ratio(tokens, result["base"]["capped_completion_tokens"])
    for metric in result["candidates"].values():
        metric["tokens_per_solve"] = ratio(tokens, metric["correct"])
        metric["solves_per_million_tokens"] = ratio(metric["correct"] * 1_000_000, tokens)
    return result


def precision_checks(records, solutions):
    groups = defaultdict(list)
    blind_checks, distinct_blind = [], {}
    source_rounds = {(k[0], k[1], r["round"]): r for k, rec in records.items() for r in rounds_of(rec)}
    for key, rec in records.items():
        expected = solutions[key[0]][key[1]]
        a = rec.get("candidate_a")
        if valid_grid(a) and rec.get("verified"):
            groups["verified_output"].append(a == expected)
            source = rec.get("candidate_a_source") or {}
            source_round = source_rounds.get((key[0], source.get("test_index", key[1]), source.get("round", 1)), {})
            repaired = source_round.get("phase") == "repair" or (
                not source_round.get("phase") and source.get("round", 1) > 1
            )
            groups["verified_repaired" if repaired else "verified_initial"].append(a == expected)
            model = rec.get("candidate_d") if rec.get("mode") == "direct_then_program" else rec.get("candidate_b")
            if valid_grid(model):
                groups["verified_agree" if model == a else "verified_disagree"].append(a == expected)
        initial_program = next((r for r in rounds_of(rec) if r.get("verification")), None)
        if initial_program:
            verification = initial_program["verification"]
            test = next((t for t in verification.get("test", []) if t["test_index"] == key[1]), {})
            produced = test.get("produced")
            if verification.get("all_train_pass"):
                groups["initial_program_train_pass"].append(valid_grid(produced) and produced == expected)
            if verification.get("visible_train_pass", verification.get("all_train_pass")):
                groups["initial_program_visible_pass"].append(valid_grid(produced) and produced == expected)
        hidden_round = next(
            (
                r
                for r in rounds_of(rec)
                if ((r.get("verification") or {}).get("heldout") or {}).get("checked")
                and (r["verification"]["heldout"].get("blind") is True)
            ),
            None,
        )
        if hidden_round:
            hidden = hidden_round["verification"]["heldout"]
            test = next((t for t in hidden_round["verification"]["test"] if t["test_index"] == key[1]), {})
            correct = valid_grid(test.get("produced")) and test["produced"] == expected
            groups["blind_visible_pass"].append(correct)
            groups["blind_heldout_pass" if hidden["pass"] else "blind_heldout_fail"].append(correct)
            blind_checks.append(hidden["pass"])
            distinct_blind[key[0], hidden_round.get("program_sha256")] = hidden["pass"]
    return {
        "test_precision": {
            name: {"correct": sum(values), "outputs": len(values), "precision": ratio(sum(values), len(values))}
            for name, values in groups.items()
        },
        "blind_heldout_pass_rate": {
            "passed": sum(blind_checks),
            "checked": len(blind_checks),
            "rate": ratio(sum(blind_checks), len(blind_checks)),
        },
        "distinct_blind_task_programs": {
            "passed": sum(distinct_blind.values()),
            "checked": len(distinct_blind),
            "rate": ratio(sum(distinct_blind.values()), len(distinct_blind)),
        },
        "heldout_not_applicable": sum(
            rec.get("mode") == "heldout_pair" and rec.get("heldout_index") is None for rec in records.values()
        ),
        "note": "Blind check is pre-reveal only. Repaired/non-blind passes are excluded; "
        "chained outputs are correlated.",
    }


def agreement_checks(records, solutions):
    result = {}
    for left, right in (("A", "B"), ("A", "D"), ("A", "C"), ("D", "C")):
        present, agrees, correct_agrees, correct_disagrees = 0, 0, 0, 0
        for key, rec in records.items():
            a, b = rec.get("candidate_" + left.lower()), rec.get("candidate_" + right.lower())
            if valid_grid(a) and valid_grid(b):
                present += 1
                if a == b:
                    agrees += 1
                    correct_agrees += a == solutions[key[0]][key[1]]
                else:
                    correct_disagrees += a == solutions[key[0]][key[1]]
        result[left + "_" + right] = {
            "both_available": present,
            "agree": agrees,
            "disagree": present - agrees,
            "agreement_rate": ratio(agrees, present),
            "agree_correct": correct_agrees,
            "agree_precision": ratio(correct_agrees, agrees),
            "left_disagree_correct": correct_disagrees,
            "left_disagree_precision": ratio(correct_disagrees, present - agrees),
        }
    return result


def analyze(run, challenges, solutions, base_run=BASE, targets=None, base_cap=102400):
    run, base_run = Path(run), Path(base_run)
    for path in (run / "records.jsonl", base_run / "records.jsonl", base_run / "submission.json"):
        if not path.is_file():
            raise ValueError(f"Missing required scoring artifact: {path}")
    if set(challenges) != set(solutions) or any(
        len(task["test"]) != len(solutions[t]) for t, task in challenges.items()
    ):
        raise ValueError("Challenge/solution coverage mismatch")
    manifest = read_json(run / "run_manifest.json", {})
    if targets is None:
        targets = manifest.get("targets")
        if targets is None and (manifest.get("args") or {}).get("targets"):
            raise ValueError("Legacy targeted run needs explicit --targets")
    expected = (
        {(e[0], int(e[1])) for e in targets}
        if targets is not None
        else {(t, j) for t in challenges for j in range(len(challenges[t]["test"]))}
    )
    if targets is not None and len(expected) != len(targets):
        raise ValueError("Duplicate target membership")
    if not expected or any(t not in challenges or not 0 <= j < len(challenges[t]["test"]) for t, j in expected):
        raise ValueError("Invalid target membership")
    snapshots = read_rows(run / "records.jsonl")
    records = latest_records(snapshots)
    if set(records) - expected:
        raise ValueError("Run contains outputs outside frozen target panel")
    base_records = latest_records(read_rows(base_run / "records.jsonl"))
    base_submission = read_json(base_run / "submission.json", {})
    base = {
        k: base_output(r, base_submission, k, solutions, base_cap) for k, r in base_records.items() if k in expected
    }
    matched = sorted(set(records) & set(base))
    completed = sorted(k for k in matched if records[k].get("complete"))
    returned_keys = {
        key
        for key, rec in records.items()
        if any(type((r.get("usage") or {}).get("completion_tokens")) is int for r in rounds_of(rec))
    }
    phases, round_counts, finish, returned = defaultdict(list), Counter(), Counter(), {}
    for key, rec in records.items():
        round_counts[len(rounds_of(rec))] += 1
        for r in rounds_of(rec):
            phase = r.get("phase") or ("program" if r["round"] == 1 else "repair")
            tokens = (r.get("usage") or {}).get("completion_tokens")
            phases[phase].append(r)
            finish[r.get("finish", "no_return")] += 1
            returned[key[0], key[1], r["round"]] = tokens
    requests = read_rows(run / "requests.jsonl")
    unknown = [r for r in requests if type(returned.get((r["task"], r["test_index"], r["round"]))) is not int]
    done = read_json(run / "DONE.json")
    events = (run / "job_events.log").read_text() if (run / "job_events.log").is_file() else ""
    wall = done.get("seconds") if done else None
    started_ct = next((line[:19] for line in events.splitlines() if line.endswith(" START")), None)
    finished_ct = next((line[:19] for line in reversed(events.splitlines()) if "FINISH rc=" in line), None)
    job_wall = (
        (datetime.fromisoformat(finished_ct) - datetime.fromisoformat(started_ct)).total_seconds()
        if (started_ct and finished_ct)
        else None
    )
    matched_metrics = cohort(matched, records, base, solutions)
    repairs_new = []
    for key, rec in records.items():
        expected_grid = solutions[key[0]][key[1]]
        first = rounds_of(rec)[0] if rounds_of(rec) else {}
        first_v = first.get("verification") or {}
        first_test = next((t for t in first_v.get("test", []) if t["test_index"] == key[1]), {})
        initial = (valid_grid(first.get("model_grid")) and first["model_grid"] == expected_grid) or (
            first_v.get("all_train_pass") and first_test.get("produced") == expected_grid
        )
        policy = policy_fields(rec)
        if not initial and any(
            valid_grid(policy[n]) and policy[n] == expected_grid for n in ("attempt_1", "attempt_2")
        ):
            repairs_new.append(list(key))
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in (run, base_run)
        for name in ("records.jsonl", "submission.json", "run_manifest.json", "DONE.json", "requests.jsonl")
        if (p := directory / name).is_file()
    }
    return {
        "schema": "program-arm-analysis-v1",
        "created_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "run": str(run),
        "mode": (manifest.get("args") or {}).get("mode")
        or next((r["mode"] for r in records.values() if r.get("mode")), "program_first"),
        "base_run": str(base_run),
        "base_cap": base_cap,
        "cap_semantics": "Base stopped parsed answers must finish within cap; base tokens=min(returned,cap). "
        "Candidate accuracy uses saved grids; cost charges all returned rounds, never duplicate snapshots.",
        "coverage": {
            "expected_outputs": len(expected),
            "snapshots": len(snapshots),
            "observed_outputs": len(records),
            "returned_outputs": len(returned_keys),
            "attempted_outputs": sum(bool(rounds_of(r)) for r in records.values()),
            "skipped_outputs": [list(k) for k, r in records.items() if r.get("skipped")],
            "complete_outputs": sum(bool(r.get("complete")) for r in records.values()),
            "missing_outputs": [list(k) for k in sorted(expected - set(records))],
            "partial_outputs": [list(k) for k, r in records.items() if not r.get("complete")],
            "done_receipt": done,
            "job_finish": "FINISH rc=" in events,
            "full_panel_terminal": bool(done)
            and set(records) == expected
            and all(r.get("complete") for r in records.values()),
        },
        "observed_matched": matched_metrics,
        "returned_matched": cohort(sorted(returned_keys & set(base)), records, base, solutions),
        "completed_matched": cohort(completed, records, base, solutions),
        "full_selected_panel_missing_unsolved": cohort(sorted(expected), records, base, solutions),
        "precision": precision_checks(records, solutions),
        "agreement": agreement_checks(records, solutions),
        "tokens_and_rounds": {
            "returned_completion_tokens": sum(t for t in returned.values() if type(t) is int),
            "returned_prompt_tokens": sum(
                (r.get("usage") or {}).get("prompt_tokens", 0) or 0 for rec in records.values() for r in rounds_of(rec)
            ),
            "round_count_histogram": dict(round_counts),
            "finish_reasons": dict(finish),
            "phases": {
                phase: {
                    "requests_returned": len(rows),
                    "completion_tokens": distribution(
                        [
                            (r.get("usage") or {}).get("completion_tokens")
                            for r in rows
                            if type((r.get("usage") or {}).get("completion_tokens")) is int
                        ]
                    ),
                    "cap_hits": sum(
                        (r.get("usage") or {}).get("completion_tokens") == r.get("max_tokens")
                        for r in rows
                        if (r.get("usage") or {}).get("completion_tokens") is not None
                    ),
                    "actual_caps": dict(Counter(r.get("max_tokens") for r in rows)),
                }
                for phase, rows in phases.items()
            },
            "launched_requests": len(requests),
            "requests_without_returned_usage": len(unknown),
            "unreported_request_keys": [[r["task"], r["test_index"], r["round"]] for r in unknown],
            "cost_is_censored": bool(unknown) or not done,
            "wall_seconds_client": wall,
            "wall_seconds_job_including_startup_cleanup": job_wall,
            "started_ct": started_ct,
            "finished_ct": finished_ct,
            "returned_outputs_per_client_hour": ratio(len(returned_keys) * 3600, wall),
            "completed_outputs_per_job_hour": ratio(
                sum(bool(records[k].get("complete")) for k in returned_keys) * 3600, job_wall
            ),
            "added_correct_beyond_initial_candidates": len(repairs_new),
            "added_correct_outputs": repairs_new,
        },
        "per_output": [
            {
                "task": k[0],
                "test_index": k[1],
                "complete": records[k].get("complete"),
                "candidates_correct": {
                    n: valid_grid(g) and g == solutions[k[0]][k[1]] for n, g in candidate_grids(records[k]).items()
                },
                "base_correct": base.get(k, {}).get("correct"),
                "rounds": len(rounds_of(records[k])),
            }
            for k in sorted(records)
        ],
        "artifact_hashes": hashes,
    }


def markdown(result):
    shared = result["observed_matched"]
    lines = [
        f"Program-arm analysis: `{result['mode']}`",
        "",
        f"Matched recorded outputs: **{shared['outputs']}**; base capped exact: **{shared['base']['correct']}**.",
        f"Panel coverage: **{result['coverage']['observed_outputs']}/{result['coverage']['expected_outputs']}**; "
        f"full panel terminal: **{result['coverage']['full_panel_terminal']}**.",
        f"Outputs with returned usage: **{result['coverage']['returned_outputs']}**; "
        f"skipped outputs: **{len(result['coverage']['skipped_outputs'])}**.",
        "",
        "| Candidate/policy | Available | Correct | New | Lost |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in shared["candidates"].items():
        lines.append(f"| {name} | {stats['available']} | {stats['correct']} | {stats['new']} | {stats['lost']} |")
    lines += [
        "",
        "Precision receipts:",
        "",
        "```json",
        json.dumps(result["precision"], indent=2),
        "```",
        "",
        "Agreement receipts:",
        "",
        "```json",
        json.dumps(result["agreement"], indent=2),
        "```",
        "",
        "Token/round receipts:",
        "",
        "```json",
        json.dumps(result["tokens_and_rounds"], indent=2),
        "```",
        "",
        "Full statistics and per-output results are in the adjacent JSON artifact.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--challenges", default=str(ROOT / "data/arc-agi-2_evaluation_challenges.json"))
    ap.add_argument("--solutions", default=str(ROOT / "data/arc-agi-2_evaluation_solutions.json"))
    ap.add_argument("--base-run", default=str(BASE))
    ap.add_argument("--base-cap", type=int, default=102400)
    ap.add_argument("--targets")
    ap.add_argument("--out", required=True, help="JSON analysis artifact, outside the Git checkout")
    ap.add_argument("--markdown")
    args = ap.parse_args(argv)
    if args.base_cap <= 0:
        ap.error("base-cap must be positive")
    manifest = read_json(Path(args.run) / "run_manifest.json", {})
    challenge_key = (manifest.get("args") or {}).get("challenges")
    recorded_hash = (manifest.get("files") or {}).get(challenge_key)
    if recorded_hash and hashlib.sha256(Path(args.challenges).read_bytes()).hexdigest() != recorded_hash:
        ap.error("Challenge file differs from the frozen run manifest")
    result = analyze(
        args.run,
        read_json(args.challenges),
        read_json(args.solutions),
        args.base_run,
        read_json(args.targets) if args.targets else None,
        args.base_cap,
    )
    result["artifact_hashes"].update(
        {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in map(Path, [args.challenges, args.solutions, *([args.targets] if args.targets else [])])
        }
    )
    for path in (Path(__file__), Path(policy_fields.__code__.co_filename)):
        result["artifact_hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path, content in ((args.out, json.dumps(result, indent=2) + "\n"), (args.markdown, markdown(result))):
        if path:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
    print(
        json.dumps(
            {
                "run": result["run"],
                "coverage": result["coverage"],
                "matched_outputs": result["observed_matched"]["outputs"],
                "candidates_correct": {n: s["correct"] for n, s in result["observed_matched"]["candidates"].items()},
                "precision": result["precision"],
                "out": args.out,
            }
        )
    )


if __name__ == "__main__":
    main()
