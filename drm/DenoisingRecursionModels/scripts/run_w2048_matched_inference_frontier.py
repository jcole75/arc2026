#!/usr/bin/env python3
"""Matched H/L/NFE/AIRV frontier on frozen W2048 cohort checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from dataset.build_arc_submission_dataset import build_submission_dataset
from kaggle_drm_runner import repair_submission, score_submission, validate_submission
from scripts.audit_airv_prefix_consistency import audit_dataset_identifier_prefixes


SCREEN_ARMS = (
    ("nfe8_l2_h3", 8, 2, 3),
    ("nfe8_l4_h3", 8, 4, 3),
    ("nfe12_l4_h3", 12, 4, 3),
    ("nfe16_l2_h3", 16, 2, 3),
    ("nfe16_l4_h3_control", 16, 4, 3),
    ("nfe24_l4_h3", 24, 4, 3),
)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".partial")
    staging.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staging.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dense_score(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    best_cells = 0
    total_cells = 0
    query_scores: list[float] = []
    shape_hits = 0
    query_count = 0
    for task_id, rows in submission.items():
        for predicted, expected in zip(rows, solutions[task_id], strict=True):
            query_count += 1
            height, width = len(expected), len(expected[0])
            total = height * width
            candidate_hits = []
            for key in ("attempt_1", "attempt_2"):
                grid = predicted[key]
                if len(grid) == height and all(len(row) == width for row in grid):
                    candidate_hits.append(
                        sum(
                            grid[r][c] == expected[r][c]
                            for r in range(height)
                            for c in range(width)
                        )
                    )
                else:
                    candidate_hits.append(0)
            best = max(candidate_hits)
            shape_hits += int(
                any(
                    len(predicted[key]) == height
                    and all(len(row) == width for row in predicted[key])
                    for key in ("attempt_1", "attempt_2")
                )
            )
            best_cells += best
            total_cells += total
            query_scores.append(best / total)
    return {
        "top2_dense_cell_micro": best_cells / total_cells,
        "top2_dense_query_macro": sum(query_scores) / len(query_scores),
        "top2_shape_query_hits": shape_hits,
        "top2_shape_query_accuracy": shape_hits / query_count,
    }


def find_submission(eval_root: Path) -> Path:
    matches = sorted(eval_root.rglob("submission.json"))
    if len(matches) != 1:
        raise ValueError(f"expected one submission below {eval_root}, found {matches}")
    return matches[0]


def prepare_data(
    *, root: Path, python: Path, challenges: Path, cohorts: list[list[str]], seed: int
) -> dict[int, dict[int, Path]]:
    datasets: dict[int, dict[int, Path]] = {}
    for cohort_index, task_ids in enumerate(cohorts):
        cohort_root = root / "data" / f"cohort_{cohort_index:04d}"
        maximum = cohort_root / "maximum_aug64"
        manifest_path = maximum / "submission_dataset_manifest.json"
        if not manifest_path.is_file():
            staging = maximum.with_name(maximum.name + ".partial")
            if staging.exists():
                shutil.rmtree(staging)
            build_submission_dataset(
                challenges_path=challenges,
                output_dir=staging,
                task_ids=task_ids,
                num_aug=64,
                seed=seed + cohort_index,
            )
            staging.rename(maximum)
        manifest = read_json(manifest_path)
        assert manifest["task_ids"] == task_ids
        assert manifest["num_aug"] == 64
        assert manifest["query_labels_available"] is False

        command = [
            str(python),
            "scripts/materialize_nested_airv_prefixes.py",
            "--source",
            str(maximum),
            "--output-root",
            str(cohort_root),
            "--budgets",
            "8",
            "16",
            "32",
            "64",
        ]
        subprocess.run(command, check=True)
        datasets[cohort_index] = {}
        audits = {}
        for budget in (8, 16, 32, 64):
            data = cohort_root / f"aug{budget}"
            audit = audit_dataset_identifier_prefixes(data, cohort_root / "aug64")
            if audit["is_nested_prefix"] is not True:
                raise ValueError(f"non-nested cohort {cohort_index} AIRV-{budget}: {audit}")
            datasets[cohort_index][budget] = data
            audits[str(budget)] = audit
        write_json(cohort_root / "prefix_audit.json", audits)
    return datasets


def run_arm(
    *,
    root: Path,
    repo: Path,
    python: Path,
    config: str,
    model_reports: dict[str, dict[str, Any]],
    cohorts: list[list[str]],
    datasets: dict[int, dict[int, Path]],
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    name: str,
    nfe: int,
    l_cycles: int,
    h_cycles: int,
    airv: int,
    eval_batch: int,
    eval_seed: int,
) -> dict[str, Any]:
    arm_root = root / "arms" / name
    report_path = arm_root / "score_report.json"
    if report_path.is_file():
        print(f"[{name}] reusing completed score", flush=True)
        return read_json(report_path)
    started = time.monotonic()
    model_scores: dict[str, Any] = {}
    for model_name, run_report in model_reports.items():
        combined: dict[str, Any] = {}
        cohort_rows = []
        for cohort_index, task_ids in enumerate(cohorts):
            label = f"cohort_{cohort_index:04d}"
            checkpoint = Path(run_report["cohorts"][label]["adapted_checkpoint"])
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            eval_root = arm_root / model_name / label / "eval"
            cached = eval_root / "cached_submission.json"
            if cached.is_file():
                submission = read_json(cached)
            else:
                eval_root.mkdir(parents=True, exist_ok=True)
                existing_submissions = sorted(eval_root.rglob("evaluators/ARC/submission.json"))
                if len(existing_submissions) == 1:
                    raw_submission = read_json(existing_submissions[0])
                    print(
                        f"[{name}/{model_name}/{label}] recovering saved evaluation output",
                        flush=True,
                    )
                else:
                    command = [
                        str(python),
                        "-u",
                        "evaluate_checkpoint.py",
                        "--config-name",
                        config,
                        "--checkpoint",
                        str(checkpoint),
                        "--output-dir",
                        str(eval_root),
                        "--step",
                        "3500",
                        f"global_batch_size={eval_batch}",
                        f"data_paths=[{datasets[cohort_index][airv]}]",
                        f"data_paths_test=[{datasets[cohort_index][airv]}]",
                        f"eval_seed={eval_seed}",
                        "eval_trajectory_mode=off",
                        f"arch.diffusion_num_inference_steps={nfe}",
                        f"arch.L_cycles={l_cycles}",
                        f"arch.H_cycles={h_cycles}",
                        "evaluators.0.pass_Ks=[1,2,5,8,16,32,64]",
                    ]
                    print(
                        f"[{name}/{model_name}/{label}] AIRV-{airv} NFE={nfe} "
                        f"L={l_cycles} H={h_cycles} batch={eval_batch}",
                        flush=True,
                    )
                    subprocess.run(command, cwd=repo, check=True)
                    raw_submission = read_json(find_submission(eval_root))
                submission, repair = repair_submission(
                    raw_submission,
                    challenges,
                    expected_task_ids=task_ids,
                )
                validate_submission(submission, challenges, expected_task_ids=task_ids)
                write_json(eval_root / "submission_repair.json", repair)
                write_json(cached, submission)
            overlap = set(combined).intersection(submission)
            if overlap:
                raise ValueError(f"duplicate cohort tasks: {sorted(overlap)}")
            combined.update(submission)
            cohort_solution = {task_id: solutions[task_id] for task_id in task_ids}
            cohort_rows.append(
                {
                    "cohort": label,
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256(checkpoint),
                    **score_submission(submission, cohort_solution),
                    **dense_score(submission, cohort_solution),
                }
            )
        validate_submission(combined, challenges)
        model_scores[model_name] = {
            **score_submission(combined, solutions),
            **dense_score(combined, solutions),
            "cohorts": cohort_rows,
        }
        write_json(arm_root / model_name / "submission.json", combined)
    report = {
        "status": "complete",
        "arm": name,
        "parameters": {
            "airv_augmentations": airv,
            "views_including_identity_upper_bound": airv + 1,
            "diffusion_num_inference_steps": nfe,
            "L_cycles": l_cycles,
            "H_cycles": h_cycles,
            "L_layers": 2,
            "eval_batch_size": eval_batch,
        },
        "models": model_scores,
        "seconds": time.monotonic() - started,
    }
    write_json(report_path, report)
    print(
        f"[{name}] complete "
        + " ".join(
            f"{model}=p1:{row['attempt_1_task_hits']}/30,p2:{row['top_2_task_hits']}/30"
            for model, row in model_scores.items()
        ),
        flush=True,
    )
    return report


def rank_key(report: dict[str, Any]) -> tuple[float, ...]:
    rows = list(report["models"].values())
    return (
        sum(row["top_2_task_accuracy"] for row in rows) / len(rows),
        min(row["top_2_task_accuracy"] for row in rows),
        sum(row["attempt_1_task_accuracy"] for row in rows) / len(rows),
        sum(row["top_2_query_accuracy"] for row in rows) / len(rows),
        sum(row["top2_dense_query_macro"] for row in rows) / len(rows),
        -float(report["seconds"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--run-2050", type=Path, required=True)
    parser.add_argument("--run-1600", type=Path, required=True)
    parser.add_argument("--config", default="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=20260820)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)

    run_paths = {"step2050k": args.run_2050, "step1600k_control": args.run_1600}
    model_reports = {}
    for name, path in run_paths.items():
        if not (path / "COMPLETE").is_file():
            raise FileNotFoundError(f"base evaluation is incomplete: {path}")
        model_reports[name] = read_json(path / "g15_3500" / "output" / "run_report.json")

    reference = model_reports["step2050k"]
    cohorts = [reference["cohorts"][f"cohort_{index:04d}"]["task_ids"] for index in range(2)]
    for report in model_reports.values():
        assert [report["cohorts"][f"cohort_{index:04d}"]["task_ids"] for index in range(2)] == cohorts
    challenge_path = args.run_2050 / "suites" / "g15_3500" / "challenges.json"
    solution_path = args.run_2050 / "suites" / "g15_3500" / "solutions.json"
    challenges, solutions = read_json(challenge_path), read_json(solution_path)
    assert set(challenges) == set(solutions) == set(cohorts[0] + cohorts[1])

    protocol = {
        "schema_version": 1,
        "status": "running",
        "purpose": "matched inference frontier on saved post-TTT W2048 cohort checkpoints",
        "base_runs": {name: str(path) for name, path in run_paths.items()},
        "challenge_sha256": sha256(challenge_path),
        "solution_sha256": sha256(solution_path),
        "cohorts": cohorts,
        "screen_arms": [dict(name=n, nfe=f, L_cycles=l, H_cycles=h) for n, f, l, h in SCREEN_ARMS],
        "selection": "label-informed shared ranking across both checkpoints; top two H3 arms receive H4 tests, then top two shared finalists receive nested AIRV-16/32/64",
        "ranking_order": ["mean_top2_task", "worst_checkpoint_top2_task", "mean_top1_task", "mean_top2_query", "mean_dense_query", "runtime"],
        "airv_ladder": "exact prefixes sliced from one AIRV-64 reservoir per cohort",
        "query_labels_visible_to_model_or_evaluator": False,
        "query_labels_used_posthoc_for_scoring_and_selection": True,
    }
    write_json(args.run_root / "protocol.json", protocol)
    datasets = prepare_data(
        root=args.run_root,
        python=args.python,
        challenges=challenge_path,
        cohorts=cohorts,
        seed=20260817,
    )

    common = dict(
        root=args.run_root,
        repo=args.repo,
        python=args.python,
        config=args.config,
        model_reports=model_reports,
        cohorts=cohorts,
        datasets=datasets,
        challenges=challenges,
        solutions=solutions,
        eval_batch=args.eval_batch,
        eval_seed=args.eval_seed,
    )
    reports = []
    arm_specs: dict[str, tuple[int, int, int]] = {}
    for name, nfe, l_cycles, h_cycles in SCREEN_ARMS:
        arm_specs[name] = (nfe, l_cycles, h_cycles)
        reports.append(run_arm(name=name, nfe=nfe, l_cycles=l_cycles, h_cycles=h_cycles, airv=8, **common))

    top_h3 = sorted(reports, key=rank_key, reverse=True)[:2]
    for parent in top_h3:
        nfe, l_cycles, _ = arm_specs[parent["arm"]]
        name = parent["arm"].rsplit("_h3", 1)[0] + "_h4"
        arm_specs[name] = (nfe, l_cycles, 4)
        reports.append(run_arm(name=name, nfe=nfe, l_cycles=l_cycles, h_cycles=4, airv=8, **common))

    finalists = sorted(reports, key=rank_key, reverse=True)[:2]
    finalist_names = [report["arm"] for report in finalists]
    for finalist in finalists:
        nfe, l_cycles, h_cycles = arm_specs[finalist["arm"]]
        for airv in (16, 32, 64):
            name = f"{finalist['arm']}_airv{airv}"
            reports.append(
                run_arm(
                    name=name,
                    nfe=nfe,
                    l_cycles=l_cycles,
                    h_cycles=h_cycles,
                    airv=airv,
                    **common,
                )
            )

    ordered = sorted(reports, key=rank_key, reverse=True)
    summary = {
        "status": "complete",
        "h3_promoted_to_h4": [report["arm"] for report in top_h3],
        "airv_ladder_finalists": finalist_names,
        "winner": ordered[0],
        "rows": reports,
    }
    write_json(args.run_root / "final_summary.json", summary)
    protocol["status"] = "complete"
    write_json(args.run_root / "protocol.json", protocol)
    (args.run_root / "COMPLETE").touch()
    print(f"inference frontier complete; winner={ordered[0]['arm']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
