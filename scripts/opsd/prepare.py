#!/usr/bin/env python3
"""Freeze 300 official training tasks, with failure enrichment and disjoint validation/pilot tasks."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import (SCHEMA, SOURCE_HASHES, digest, file_hash, now, output_path, read_json,
                                size_key, validate_sources, write_json)


def select(challenges, solutions, evaluation, profile, count=300, validation=30, pilot=30, seed=20261010):
    validate_sources(challenges, solutions, evaluation)
    if count <= validation + pilot or any(x % 2 for x in (count, validation, pilot)):
        raise ValueError("Balanced panel and role counts must be even and leave training tasks")
    if set(profile) != set(challenges):
        raise ValueError("Difficulty profile must cover exactly the official training split")
    wrong, correct_outputs, total_outputs = [], 0, 0
    for tid, task in challenges.items():
        if len(profile[tid]) != len(task["test"]):
            raise ValueError("Difficulty profile output count mismatch")
        failed = False
        for j, item in enumerate(profile[tid]):
            ok = item["attempt_1"] == solutions[tid][j]
            correct_outputs += ok; total_outputs += 1; failed |= not ok
        if failed:
            wrong.append(tid)
    strata = [wrong, list(set(challenges) - set(wrong))]
    roles = {"train": [], "validation": [], "pilot": []}
    chosen = []
    for pool in strata:
        ranked = sorted(pool, key=lambda tid: (size_key(challenges[tid]), digest({"seed": seed, "task": tid})))
        if len(ranked) < count // 2:
            raise ValueError("Not enough tasks for the 1:1 failed/successful selection")
        ids = ranked[:count // 2]; chosen.extend(ids)
        shuffled = sorted(ids, key=lambda tid: digest({"seed": seed, "role": tid}))
        roles["validation"].extend(shuffled[:validation // 2])
        roles["pilot"].extend(shuffled[validation // 2:(validation + pilot) // 2])
        roles["train"].extend(shuffled[(validation + pilot) // 2:])
    ordered = lambda ids: sorted(ids, key=lambda t: (size_key(challenges[t]), t))
    roles = {r: ordered(ids) for r, ids in roles.items()}
    bootstrap = ordered(set(wrong) & set(roles["train"]))[:64]
    return ordered(chosen), roles, bootstrap, {
        "profile_correct_outputs": correct_outputs, "profile_outputs": total_outputs,
        "profile_failed_tasks": len(wrong), "selected_failed_tasks": count // 2,
        "selected_successful_tasks": count // 2,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training-challenges", required=True); ap.add_argument("--training-solutions", required=True)
    ap.add_argument("--eval-challenges", required=True); ap.add_argument("--holdout-ids", required=True)
    ap.add_argument("--profile-submission", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=300); ap.add_argument("--validation", type=int, default=30)
    ap.add_argument("--pilot", type=int, default=30); ap.add_argument("--seed", type=int, default=20261010)
    a = ap.parse_args(); out = output_path(a.out)
    paths = {"training_challenges": a.training_challenges, "training_solutions": a.training_solutions,
             "eval_challenges": a.eval_challenges}
    for name, path in paths.items():
        if file_hash(path) != SOURCE_HASHES[name]:
            raise ValueError("Unrecognized official source hash: " + name)
    challenges, solutions, evaluation = [read_json(paths[k]) for k in paths]
    holdout = read_json(a.holdout_ids)["task_ids"]
    if len(holdout) != 30 or len(evaluation) != 120 or not set(holdout) <= set(evaluation):
        raise ValueError("Expected eval120 = eval90 + holdout30")
    chosen, roles, bootstrap, stats = select(challenges, solutions, evaluation,
                                            read_json(a.profile_submission), a.count, a.validation, a.pilot, a.seed)
    tasks = {t: challenges[t] for t in chosen}
    artifacts = {"challenges.json": tasks, "host/solutions.json": {t: solutions[t] for t in chosen},
                 "host/excluded_eval120_ids.json": sorted(evaluation), "bootstrap_ids.json": bootstrap}
    for role, ids in roles.items():
        artifacts[f"{role}_challenges.json"] = {t: challenges[t] for t in ids}
    artifacts["bootstrap_challenges.json"] = {t: challenges[t] for t in bootstrap}
    artifacts["corpus_challenges.json"] = {t: challenges[t] for t in chosen if t not in roles["pilot"]}
    for name, value in artifacts.items():
        write_json(out / name, value)
    manifest = {"schema": SCHEMA, "created_ct": now(), "source": "official ARC-AGI-2 training only; no RE-ARC yet",
                "source_sha256": SOURCE_HASHES, "profile_submission_sha256": file_hash(a.profile_submission),
                "holdout_ids_file_sha256": file_hash(a.holdout_ids), "selection_stats": stats,
                "selection": "150 smallest previously failed tasks + 150 smallest previously successful tasks",
                "size_order": "maximum grid area, then total cells; split by seeded task hash within each stratum",
                "seed": a.seed, "task_ids": chosen, "task_ids_sha256": digest(chosen), "roles": roles,
                "role_ids_sha256": {r: digest(v) for r, v in roles.items()}, "bootstrap_ids": bootstrap,
                "bootstrap_ids_sha256": digest(bootstrap), "eval120_ids_sha256": digest(sorted(evaluation)),
                "holdout30_ids_sha256": digest(sorted(holdout)),
                "eval90_ids_sha256": digest(sorted(set(evaluation) - set(holdout))),
                "files_sha256": {n: file_hash(out / n) for n in artifacts},
                "per_task": [{"task": t, "challenge_sha256": digest(challenges[t]),
                              "solution_sha256": digest(solutions[t]), "max_grid_cells": size_key(challenges[t])[0],
                              "total_cells": size_key(challenges[t])[1], "test_outputs": len(challenges[t]["test"])}
                             for t in chosen]}
    write_json(out / "manifest.json", manifest)
    print(__import__("json").dumps({"out": str(out), "manifest_sha256": file_hash(out / "manifest.json"),
                                  "task_ids_sha256": manifest["task_ids_sha256"], **stats,
                                  "roles": {r: len(v) for r, v in roles.items()}, "bootstrap": len(bootstrap)}))


if __name__ == "__main__":
    main()
