#!/usr/bin/env python3
"""Host-score paired attempt-1 capped exact solves and tokens, with task-level bootstrap intervals."""
import argparse
import json
import random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import SCHEMA, SOURCE_HASHES, file_hash, grid_ok, load_panel, now, output_path, read_json, write_json


def score_run(run, tasks, solutions, cap):
    run = Path(run); submission = read_json(run / "submission.json")
    records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines() if line.strip()]
    return score_records(records, submission, tasks, solutions, cap)


def score_records(rows, submission, tasks, solutions, cap):
    """Score a frozen record snapshot with the same production-cap semantics."""
    expected = {(t, j) for t in tasks for j in range(len(tasks[t]["test"]))}
    records = {}
    for r in rows:
        if r.get("attempt") != 1:
            raise ValueError("Comparison requires attempt 1 only")
        key = (r["task"], r["test_index"])
        if key not in expected or key in records:
            raise ValueError("Extra/duplicate task-output in scoring run")
        records[key] = r
    out, errors = {}, []
    for key, r in records.items():
        tokens = (r.get("usage") or {}).get("completion_tokens")
        if r.get("error") or r.get("skipped") or type(tokens) is not int or tokens < 0:
            errors.append(list(key)); continue
        t, j = key
        answer = submission[t][j]["attempt_1"]
        solved = bool(r.get("parsed") is True and r.get("finish") == "stop" and grid_ok(answer)
                      and tokens <= cap and answer == solutions[t][j])
        out[key] = {"correct": solved, "tokens": min(tokens, cap), "raw_tokens": tokens,
                    "over_cap": tokens > cap, "finish": r.get("finish")}
    return out, {"expected_outputs": len(expected), "records": len(records),
                 "missing": [list(k) for k in sorted(expected - set(records))], "errors_or_unknown_tokens": errors,
                 "complete": set(out) == expected, "raw_tokens": sum(r["raw_tokens"] for r in out.values()),
                 "capped_tokens": sum(r["tokens"] for r in out.values()), "capped_exact_solves": sum(r["correct"] for r in out.values())}


def paired(base, candidate, replications=3000, seed=20261010):
    shared = sorted(set(base) & set(candidate))
    if not shared:
        raise ValueError("No completed shared task-outputs")
    groups = {}
    for key in shared:
        groups.setdefault(key[0], []).append(key)
    values = [(sum(candidate[k]["correct"] - base[k]["correct"] for k in keys),
               sum(base[k]["tokens"] for k in keys), sum(candidate[k]["tokens"] for k in keys))
              for keys in groups.values()]
    rng = random.Random(seed); solve_draws, token_draws = [], []
    for _ in range(replications):
        draw = [rng.choice(values) for _ in values]
        solve_draws.append(sum(v[0] for v in draw))
        denom = sum(v[1] for v in draw)
        if denom:
            token_draws.append(sum(v[2] for v in draw) / denom)
    interval = lambda x: [sorted(x)[int(0.025 * len(x))], sorted(x)[min(len(x) - 1, int(0.975 * len(x)))]] if x else None
    b_s = sum(base[k]["correct"] for k in shared); c_s = sum(candidate[k]["correct"] for k in shared)
    b_t = sum(base[k]["tokens"] for k in shared); c_t = sum(candidate[k]["tokens"] for k in shared)
    return {"shared_outputs": len(shared), "shared_tasks": len(groups), "base_solves": b_s, "candidate_solves": c_s,
            "paired_new_solves": c_s - b_s, "solve_delta_task_bootstrap_95ci": interval(solve_draws),
            "base_capped_tokens": b_t, "candidate_capped_tokens": c_t,
            "paired_token_ratio": c_t / b_t if b_t else None, "token_ratio_task_bootstrap_95ci": interval(token_draws),
            "base_tokens_per_solve": b_t / b_s if b_s else None,
            "candidate_tokens_per_solve": c_t / c_s if c_s else None,
            "new_correct_outputs": [list(k) for k in shared if candidate[k]["correct"] and not base[k]["correct"]],
            "lost_correct_outputs": [list(k) for k in shared if base[k]["correct"] and not candidate[k]["correct"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=["pilot", "eval120"], required=True)
    ap.add_argument("--panel", required=True); ap.add_argument("--base-run", required=True)
    ap.add_argument("--candidate-run", required=True); ap.add_argument("--deployment-proof", required=True)
    ap.add_argument("--eval-challenges"); ap.add_argument("--eval-solutions")
    ap.add_argument("--cap", type=int, default=102400); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cap != 102400:
        ap.error("The C1 production-cap pilot gate is frozen at 102400 generated tokens")
    manifest, panel_tasks, panel_solutions = load_panel(a.panel)
    proof = read_json(a.deployment_proof)
    if proof.get("passed") is not True or proof.get("purpose") != "deployment":
        raise ValueError("Deployment application check missing")
    if proof["panel_task_ids_sha256"] != manifest["task_ids_sha256"]:
        raise ValueError("Application check belongs to another panel")
    if a.scope == "pilot":
        ids = manifest["roles"]["pilot"]
        tasks, solutions = {t: panel_tasks[t] for t in ids}, {t: panel_solutions[t] for t in ids}
    else:
        if file_hash(a.eval_challenges) != SOURCE_HASHES["eval_challenges"]:
            raise ValueError("Eval120 challenge hash mismatch")
        tasks, solutions = read_json(a.eval_challenges), read_json(a.eval_solutions)
    if set(tasks) != set(solutions) or any(len(t["test"]) != len(solutions[k]) for k, t in tasks.items()):
        raise ValueError("Scoring solution coverage mismatch")
    candidate_server = read_json(Path(a.candidate_run).parent / "server_receipt.json")
    if (not candidate_server.get("adapter") or proof["adapter_sha256"] != file_hash(
            Path(candidate_server["adapter"]) / "adapter_model.safetensors")):
        raise ValueError("Candidate run is not bound to the checked adapter")
    base, b_status = score_run(a.base_run, tasks, solutions, a.cap)
    candidate, c_status = score_run(a.candidate_run, tasks, solutions, a.cap)
    result = {"schema": SCHEMA, "created_ct": now(), "scope": a.scope, "cap": a.cap,
              "panel_task_ids_sha256": manifest["task_ids_sha256"], "adapter_sha256": proof["adapter_sha256"],
              "base_completeness": b_status, "candidate_completeness": c_status,
              "paired": paired(base, candidate), "deployment_proof_sha256": file_hash(a.deployment_proof),
              "run_files_sha256": {name: {f: file_hash(Path(run) / f) for f in ("records.jsonl", "submission.json")}
                                   for name, run in (("base", a.base_run), ("candidate", a.candidate_run))},
              "cap_semantics": "Count exact outputs finished at/before cap; tokens=min(observed,cap). Over-cap final grids do not count."}
    p = result["paired"]
    # Bounded pilot screen, not a claim of significance. Report its full task-bootstrap CI.
    result["passed_pilot_gate"] = bool(a.scope == "pilot" and b_status["complete"] and c_status["complete"]
        and p["paired_new_solves"] > 0 and p["base_tokens_per_solve"] is not None
        and p["candidate_tokens_per_solve"] <= p["base_tokens_per_solve"])
    write_json(output_path(a.out), result); print(json.dumps(result))


if __name__ == "__main__":
    main()
