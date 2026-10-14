#!/usr/bin/env python3
"""C18 host-only scoring: low/EOS repair runs, pairwise slot unions, arm-e and q21 D.

Usage: low_union_analyze.py --run identity=PATH --run rot90=PATH
       --run identity2=PATH --reference-run ARM_E --xhigh-run Q21 --out report.json
No model requests. Missing/partial outputs are unsolved on the fixed panel and
are separately identified; matched comparisons use only returned outputs.
"""

import argparse
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


try:
    from .direct_arm import GridFrame
except ImportError:
    from direct_arm import GridFrame


def read_json(path):
    return json.loads(Path(path).read_text())


def valid_grid(grid):
    return (isinstance(grid, list) and bool(grid) and all(
        isinstance(row, list) and bool(row) and all(type(c) is int and 0 <= c <= 9 for c in row)
        for row in grid) and len({len(row) for row in grid}) == 1)


def fraction(n, d):
    return n / d if d else None


def load_records(path, *, snapshots=False):
    result = {}
    if not path.is_file():
        return result
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["task"], row["test_index"]
        if row.get("attempt") != 1 or type(key[1]) is not int:
            raise ValueError("Expected one single-output attempt-1 candidate: " + str(key))
        if key in result:
            if not snapshots:
                raise ValueError("Duplicate output record: " + str(key))
            previous = result[key]
            if len(row.get("rounds", [])) < len(previous.get("rounds", [])):
                raise ValueError("Non-monotonic q21 snapshot: " + str(key))
            if previous.get("direct_usage") is not None and any(
                previous.get(f) != row.get(f) for f in ("candidate_d", "direct_usage", "direct_finish")
            ):
                raise ValueError("q21 direct candidate changed between snapshots: " + str(key))
        result[key] = row
    return result


def usage_sum(rows, field="usage"):
    return {token: sum((row.get(field) or {}).get(token, 0) or 0 for row in rows.values())
            for token in ("prompt_tokens", "completion_tokens", "total_tokens")}


def cost_metrics(solves, usage):
    completion = usage["completion_tokens"]
    return {**usage, "completion_tokens_per_solve": fraction(completion, solves),
            "solves_per_million_completion_tokens": fraction(solves * 1_000_000, completion)}


def slot_grid(submission, key):
    try:
        return submission[key[0]][key[1]]["attempt_1"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("Missing submission slot for record: " + str(key)) from None


def validate_frame(row, grid, parsed, manifest):
    if "grid" not in row:
        return None
    frame = GridFrame(row.get("augment", "none"), row.get("color_perm_seed"))
    if row.get("color_perm") != frame.metadata()["color_perm"]:
        raise ValueError("Recorded color permutation disagrees with its seed")
    if frame.inverse(row.get("raw_grid")) != row["grid"]:
        raise ValueError("Raw/inverted candidate mismatch")
    if parsed and row["grid"] != grid:
        raise ValueError("Submission does not contain the inverted candidate")
    if row.get("repair_requested") and frame.inverse(row.get("repair_raw_grid")) != row.get("repair_grid"):
        raise ValueError("Raw/inverted repair mismatch")
    if manifest and any(row.get(f) != manifest.get(f) for f in frame.metadata()):
        raise ValueError("Record frame disagrees with manifest")
    return frame.augment, frame.color_seed


def validate_repair(row, grid, parsed):
    if row.get("repair_parsed") and not (
        row.get("repair_requested") and row.get("initial_finish") == "stop"
        and row.get("initial_parsed") is False and row.get("repair_grid") == grid and parsed
    ):
        raise ValueError("Repair has no eligible/inverted candidate provenance")
    if row.get("repair_requested") and row.get("repair_usage"):
        for token, value in usage_sum({"record": row}).items():
            expected = (row.get("initial_usage") or {}).get(token, 0) or 0
            expected += (row["repair_usage"].get(token, 0) or 0)
            if expected != value:
                raise ValueError("Effective usage must include initial + repair exactly once")
    return bool(row.get("repair_parsed"))


def q21_direct(row):
    if row.get("mode") != "direct_then_program":
        raise ValueError("Xhigh baseline must be q21 direct_then_program candidate D")
    grid, usage, finish = row.get("candidate_d"), row.get("direct_usage"), row.get("direct_finish")
    direct = next((r for r in row.get("rounds", []) if r.get("phase") == "direct"), {})
    if direct.get("model_grid") != grid or direct.get("usage") != usage or direct.get("finish") != finish:
        raise ValueError("q21 candidate D provenance disagrees with its direct phase")
    return grid, {"usage": usage, "finish": finish, "parsed": grid is not None,
                  "error": direct.get("error"), "seconds": direct.get("seconds"), "skipped": row.get("skipped")}


def has_usage(usage):
    return isinstance(usage, dict) and type(usage.get("completion_tokens")) is int


def job_wall(run):
    events = run / "job_events.log"
    if not events.is_file():
        return None, False
    text = events.read_text()
    terminal = "FINISH rc=" in text
    timestamps = [datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
                  for line in text.splitlines() if " START" in line or " FINISH" in line]
    elapsed = (timestamps[-1] - timestamps[0]).total_seconds() if terminal and len(timestamps) >= 2 else None
    return elapsed, terminal


def source(run, panel, solutions, *, q21=False, baseline=False):  # noqa: PLR0912
    run = Path(run)
    rows = load_records(run / "records.jsonl", snapshots=q21)
    if not baseline and set(rows) - panel:
        raise ValueError("Run contains outputs outside the frozen panel")
    rows = {key: row for key, row in rows.items() if key in panel}
    sub = read_json(run / "submission.json") if (run / "submission.json").is_file() else {}
    manifest = read_json(run / "run_manifest.json") if (run / "run_manifest.json").is_file() else {}
    if not baseline and manifest.get("targets") is not None:
        selected = {(e[0], e[1]) for e in manifest["targets"]}
        if selected != panel:
            raise ValueError("Manifest target panel changed")
    candidates, returned, stop_correct, correct, recovered = {}, set(), set(), set(), set()
    normalized = {}
    frames = set()
    for key, row in rows.items():
        if q21:
            grid, effective = q21_direct(row)
            normalized[key] = effective
            usage, finish = effective["usage"], effective["finish"]
            parsed = effective["parsed"] and not effective["error"]
        else:
            grid, usage, finish = slot_grid(sub, key), row.get("usage"), row.get("finish")
            parsed = row.get("parsed") is True and not row.get("error") and not row.get("skipped")
            normalized[key] = row
            frame = validate_frame(row, grid, parsed, manifest)
            if frame:
                frames.add(frame)
            if validate_repair(row, grid, parsed):
                recovered.add(key)
        if has_usage(usage):
            returned.add(key)
        if parsed and valid_grid(grid):
            candidates[key] = grid
            if grid == solutions[key[0]][key[1]]:
                correct.add(key)
                if finish == "stop":
                    stop_correct.add(key)
    if len(frames) > 1:
        raise ValueError("Run mixes augmentation frames")
    if baseline and not q21 and set(rows) != panel:
        raise ValueError("Arm-e baseline must cover the identical 40-output panel")
    usage = usage_sum(normalized)
    repair_usage = usage_sum(rows, "repair_usage") if not q21 else dict.fromkeys(usage, 0)
    requests = sum(bool(row.get("repair_requested")) for row in rows.values()) if not q21 else 0
    eligible = sum(row.get("initial_finish", row.get("finish")) == "stop"
                   and row.get("initial_parsed", row.get("parsed")) is False for row in rows.values()) if not q21 else 0
    unknown_initial = sum(not has_usage(r.get("initial_usage") if r.get("repair_requested") else r.get("usage"))
                          for r in normalized.values())
    # Effective initial usage may exist even if the separate continuation never returned usage.
    unknown_repair = sum(bool(r.get("repair_requested")) and not has_usage(r.get("repair_usage"))
                         for r in rows.values()) if not q21 else 0
    complete = set(rows) == panel and returned == panel
    elapsed, terminal = job_wall(run)
    values = [(r.get("usage") or {}).get("completion_tokens") for r in normalized.values()]
    values = [v for v in values if type(v) is int]
    stats = {
        "path": str(run.resolve()), "outputs": len(panel), "observed_outputs": len(rows),
        "returned_outputs": len(returned), "missing_outputs": [list(k) for k in sorted(panel - set(rows))],
        "unreturned_outputs": [list(k) for k in sorted(panel - returned)],
        "records_complete": set(rows) == panel,
        "complete": complete, "terminal_receipt": terminal, "done_receipt": (run / "DONE.json").is_file(),
        "state": "not_started" if not run.exists() else ("terminal" if terminal else "snapshot"),
        "parsed_outputs": len(candidates), "solves": len(correct), "accuracy": fraction(len(correct), len(panel)),
        "stop_only_solves": len(stop_correct), "parsed_precision": fraction(len(correct), len(candidates)),
        "tokens": cost_metrics(len(correct), usage),
        "initial_tokens": {k: usage[k] - repair_usage[k] for k in usage},
        "repair": {"eligible_eos_outputs": eligible, "requests": requests, "recovered_answers": len(recovered),
                   "recovered_correct": len(recovered & correct),
                   "answer_yield_per_request": fraction(len(recovered), requests),
                   "answer_yield_per_eligible": fraction(len(recovered), eligible),
                   "precision": fraction(len(recovered & correct), len(recovered)),
                   "tokens": cost_metrics(len(recovered & correct), repair_usage)},
        "usage_complete": complete and not unknown_initial and not unknown_repair,
        "records_without_usage": unknown_initial, "repairs_without_usage": unknown_repair,
        "error_outputs": sum(bool(r.get("error")) for r in normalized.values()),
        "skipped_outputs": sum(bool(r.get("skipped")) for r in normalized.values()),
        "median_completion_tokens": statistics.median(values) if values else None,
        "job_wall_seconds": elapsed, "solves_per_job_hour": fraction(len(correct) * 3600, elapsed),
        "request_seconds": sum(r.get("seconds", 0) or 0 for r in normalized.values()),
        "frame": {"augment": next(iter(frames))[0], "color_perm_seed": next(iter(frames))[1]} if frames else None,
        "correct_keys": [list(k) for k in sorted(correct)],
        "recovered_correct_keys": [list(k) for k in sorted(recovered & correct)],
    }
    if q21:
        stats["cost_semantics"] = "Only direct_usage/phase=direct; program and repair rounds excluded."
        stats["enclosing_q21_job_wall_seconds"] = elapsed
        stats["job_wall_seconds"] = stats["solves_per_job_hour"] = None
    return {"stats": stats, "correct": correct, "returned": returned, "stop_correct": stop_correct}


def comparison(left, right, panel):
    lc, rc = left["correct"] & panel, right["correct"] & panel
    return {"outputs": len(panel), "left_solves": len(lc), "right_solves": len(rc),
            "union_solves": len(lc | rc), "overlap": len(lc & rc),
            "new_vs_right": len(lc - rc), "lost_vs_right": len(rc - lc),
            "new_keys": [list(k) for k in sorted(lc - rc)], "lost_keys": [list(k) for k in sorted(rc - lc)]}


def versus_baselines(left, baselines, panel):
    result = {}
    for name, base in baselines.items():
        cost, base_cost = left["stats"]["tokens"], base["stats"]["tokens"]
        result[name] = {
            "full_panel_missing_unsolved": comparison(left, base, panel),
            "matched_returned": comparison(left, base, left["returned"] & base["returned"]),
            "cost": {
                "left_completion_tokens": cost["completion_tokens"],
                "baseline_completion_tokens": base_cost["completion_tokens"],
                "completion_tokens_ratio": fraction(cost["completion_tokens"], base_cost["completion_tokens"]),
                "tokens_per_solve_ratio": fraction(cost["completion_tokens_per_solve"],
                                                   base_cost["completion_tokens_per_solve"])
                if cost["completion_tokens_per_solve"] is not None else None,
                "both_usage_complete": left["stats"]["usage_complete"] and base["stats"]["usage_complete"],
            },
        }
    return result


def analyze(runs, reference_run, targets, challenges, solutions, *, xhigh_run=None, expected_outputs=40):
    entries, ch, sol = read_json(targets), read_json(challenges), read_json(solutions)
    panel = {(e[0], e[1]) for e in entries}
    if len(entries) != len(panel) or len(panel) != expected_outputs:
        raise ValueError("Frozen output panel has wrong size or duplicates")
    if any(t not in ch or t not in sol or type(j) is not int or not 0 <= j < len(ch[t]["test"])
           or len(ch[t]["test"]) != len(sol[t]) for t, j in panel):
        raise ValueError("Challenge/solution membership or test counts mismatch")
    baselines = {"arm_e": source(reference_run, panel, sol, baseline=True)}
    if xhigh_run and (Path(xhigh_run) / "records.jsonl").is_file():
        baselines["xhigh_q21_D"] = source(xhigh_run, panel, sol, q21=True, baseline=True)
    sources = {name: source(path, panel, sol) for name, path in runs.items()}
    result = {
        "schema": "arc2-low-union-c18-v1",
        "created_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
        "outputs": len(panel), "tasks": len({k[0] for k in panel}),
        "scoring_semantics": "Exact valid parsed candidates, including length-finished grids; "
        "stop-only solves also reported. No [[0]] placeholders without parsed provenance. "
        "Pairwise unions use one attempt-1 grid from each run as two slots. "
        "Missing outputs count unsolved on the fixed panel; matched-returned comparisons are separate. "
        "Observed effective usage includes initial plus inline repair once. Interrupted/unreturned usage is unknown.",
        "baselines": {name: value["stats"] for name, value in baselines.items()},
        "xhigh_status": "available" if "xhigh_q21_D" in baselines else "unavailable",
        "runs": {}, "pairwise_unions": {},
    }
    for name, value in sources.items():
        result["runs"][name] = {**value["stats"], "vs_baselines": versus_baselines(value, baselines, panel)}
    for left_name, right_name in combinations(sources, 2):
        left, right = sources[left_name], sources[right_name]
        union = {"correct": left["correct"] | right["correct"],
                 "returned": left["returned"] & right["returned"]}
        combined = {k: left["stats"]["tokens"][k] + right["stats"]["tokens"][k]
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        union["stats"] = {"tokens": cost_metrics(len(union["correct"]), combined),
                          "usage_complete": left["stats"]["usage_complete"] and right["stats"]["usage_complete"]}
        result["pairwise_unions"][left_name + "+" + right_name] = {
            **comparison(left, right, panel), "solves": len(union["correct"]),
            "accuracy": fraction(len(union["correct"]), len(panel)),
            "stop_only_solves": len(left["stop_correct"] | right["stop_correct"]),
            "both_returned_outputs": len(union["returned"]),
            "complete": left["stats"]["complete"] and right["stats"]["complete"],
            "usage_complete": left["stats"]["usage_complete"] and right["stats"]["usage_complete"],
            "tokens": cost_metrics(len(union["correct"]), combined),
            "matched_returned": comparison(left, right, union["returned"]),
            "vs_baselines": versus_baselines(union, baselines, panel),
        }
    paths = [Path(targets), Path(challenges), Path(solutions), Path(__file__),
             Path(__file__).with_name("direct_arm.py")]
    for path in [Path(reference_run), *(Path(p) for p in runs.values()), *([Path(xhigh_run)] if xhigh_run else [])]:
        paths.extend(path / n for n in
                     ("records.jsonl", "submission.json", "run_manifest.json", "DONE.json", "job_events.log"))
    result["sha256"] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    return result


def markdown(result):
    lines = ["# C18 host grading", "", f"Created: {result['created_ct']}; fixed outputs: {result['outputs']}.", "",
             "| Run | Returned | Parsed | Solves | Repair answers / correct | "
             "Completion tokens | Tokens / solve | Complete |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
    for name, stats in {**result["baselines"], **result["runs"]}.items():
        repair, tokens = stats["repair"], stats["tokens"]
        per_solve = tokens["completion_tokens_per_solve"]
        per_solve_text = f"{per_solve:,.2f}" if per_solve is not None else "n/a"
        lines.append(f"| {name} | {stats['returned_outputs']} | {stats['parsed_outputs']} | {stats['solves']} | "
                     f"{repair['recovered_answers']} / {repair['recovered_correct']} | "
                     f"{tokens['completion_tokens']:,} | {per_solve_text} | {stats['complete']} |")
    lines += ["", "| Two slots | Solves | Overlap | Added by second run | Completion tokens | Complete |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, stats in result["pairwise_unions"].items():
        lines.append(f"| {name} | {stats['solves']} | {stats['overlap']} | {stats['lost_vs_right']} | "
                     f"{stats['tokens']['completion_tokens']:,} | {stats['complete']} |")
    lines += ["", "| Candidate | Baseline | Candidate solves | Baseline solves | "
              "New | Lost | Union | Matched returned |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, stats in {**result["runs"], **result["pairwise_unions"]}.items():
        for base, comparison_stats in stats["vs_baselines"].items():
            full = comparison_stats["full_panel_missing_unsolved"]
            matched = comparison_stats['matched_returned']['outputs']
            lines.append(f"| {name} | {base} | {full['left_solves']} | {full['right_solves']} | "
                         f"{full['new_vs_right']} | {full['lost_vs_right']} | {full['union_solves']} | {matched} |")
    lines += ["", result["scoring_semantics"], "",
              "An arm-e + two-low union is a three-candidate diagnostic; "
              "only each low pair is a valid two-slot policy.",
              "Full provenance, repair yield/precision and missing/unknown costs are in the accompanying JSON."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--reference-run", required=True)
    ap.add_argument("--xhigh-run")
    ap.add_argument("--targets", default="data/dev_slices/dev40_eval120_armE_20261013.json")
    ap.add_argument("--challenges", default="data/arc-agi-2_evaluation_challenges.json")
    ap.add_argument("--solutions", default="data/arc-agi-2_evaluation_solutions.json")
    ap.add_argument("--expected-outputs", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--markdown")
    args = ap.parse_args()
    runs = {}
    for item in args.run:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in runs or name in ("arm_e", "xhigh_q21_D"):
            ap.error("Each --run must have a unique NAME=PATH")
        runs[name] = path
    result = analyze(runs, args.reference_run, args.targets, args.challenges, args.solutions,
                     xhigh_run=args.xhigh_run, expected_outputs=args.expected_outputs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(markdown(result))
    print(json.dumps({"outputs": result["outputs"],
                      "baselines": {n: s["solves"] for n, s in result["baselines"].items()},
                      "runs": {n: s["solves"] for n, s in result["runs"].items()},
                      "unions": {n: s["solves"] for n, s in result["pairwise_unions"].items()}}))


if __name__ == "__main__":
    main()
