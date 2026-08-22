#!/usr/bin/env python3
"""Run two-seed equal-time finals for the policy primary and backup."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.codet5_compute_match_registry import (
    BASE,
    EXPANDED_PILOTS,
    START_STEP,
    by_name,
    candidates,
    encoder_selection_overrides,
)
from scripts.split_drm_eval_pool import validate_materialized_contract


ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_compute_match_20260816")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
PILOTS = Path(os.environ.get("DRM_PILOT_RUN", str(EXPANDED_PILOTS)))
LR_RUN = Path(os.environ.get("DRM_LR_RUN", str(BASE / "runs/drm_w1280_codet5_compute_match_lr_screen_20260816")))
POLICY_FRONTIER = Path(
    os.environ.get(
        "DRM_POLICY_FRONTIER_RUN",
        str(BASE / "runs/drm_w1280_codet5_policy_frontier_20260816"),
    )
)
RUN = Path(os.environ.get("DRM_RUN_ROOT", str(BASE / "runs/drm_w1280_codet5_compute_matched_finals_20260816")))
LARGE_MODEL = BASE / "models/codet5_large_20260815"
SMALL_MODEL = BASE / "models/codet5_small_exact_kaggle_input_20260816"
XFORMERS = BASE / "deps/xformers_0_0_30_torch270_cu128_20260816"
NVARC = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
PROBE_SPLIT = BASE / "data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816"
FINAL_HOLDOUT = PROBE_SPLIT / "final_holdout32"
WALL_BUDGET = float(os.environ.get("DRM_FINAL_WALL_SECONDS", "900"))
WALL_TOLERANCE = float(os.environ.get("DRM_FINAL_WALL_TOLERANCE", "0.10"))

CANDIDATES = tuple(candidate.name for candidate in candidates())


def policy_finalists(payload: dict[str, object]) -> tuple[str, str]:
    if payload.get("policy_version") != "architecture-frontier-v1":
        raise RuntimeError("frontier payload has the wrong policy version")
    if payload.get("track") != "B" or payload.get("architecture_scaling_claim") is not False:
        raise RuntimeError("frontier payload is not a local Track-B result")
    names = payload.get("finalists")
    if not isinstance(names, list) or len(names) != 2 or len(set(names)) != 2:
        raise RuntimeError("policy frontier must provide one primary and one backup")
    registered = set(CANDIDATES)
    if any(not isinstance(name, str) or name not in registered for name in names):
        raise RuntimeError("policy frontier contains an unknown finalist")
    return names[0], names[1]


def frontier_configuration(name: str, payload: dict[str, object]) -> dict[str, float]:
    rows = payload.get("best_by_family")
    if not isinstance(rows, list):
        raise RuntimeError("policy frontier has no family frontier rows")
    matches = [row for row in rows if isinstance(row, dict) and row.get("candidate") == name]
    if len(matches) != 1 or not isinstance(matches[0].get("proposal"), dict):
        raise RuntimeError(f"policy frontier configuration ambiguity for {name}")
    proposal = matches[0]["proposal"]
    return {
        key: float(proposal[key])
        for key in ("peak_lr", "warmup_fraction", "lr_min_ratio", "weight_decay")
    }


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def wait_for_complete(root: Path) -> None:
    while not (root / "COMPLETE").is_file():
        if (root / "FAILED").is_file():
            raise RuntimeError(f"dependency failed: {root}")
        time.sleep(30)


def model_path(name: str) -> Path:
    return by_name(name).model_path


def train_config(name: str) -> str:
    return by_name(name).train_config


def eval_config(name: str) -> str:
    return by_name(name).eval_config


def layer_limit(name: str) -> int:
    return by_name(name).encoder_layer_limit


def layer_indices(name: str) -> tuple[int, ...]:
    return by_name(name).encoder_layer_indices


def max_length(name: str) -> int:
    return by_name(name).max_prompt_tokens


def source_checkpoint(name: str) -> Path:
    return by_name(name).source_checkpoint


def attention_backend(name: str) -> str:
    return by_name(name).attention_backend


def rank(row: dict[str, object]) -> tuple[float, ...]:
    return (
        float(row["pass_at_2"]),
        float(row["pass_at_10"]),
        float(row["pass_at_1"]),
        float(row["cell_accuracy"]),
        -float(row["lm_loss"]),
    )


def stream_process(command: list[str], log_path: Path, env: dict[str, str]) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        status = process.wait()
    return status, time.monotonic() - started


def selected_lr_row(name: str, lr_payload: dict[str, object]) -> dict[str, object]:
    selected = lr_payload["selected"]  # type: ignore[index]
    peak = float(selected[name]["peak_lr"])  # type: ignore[index]
    rows = [
        row
        for row in lr_payload["rows"]  # type: ignore[index]
        if row["candidate"] == name and float(row["peak_lr"]) == peak
    ]
    if len(rows) != 1:
        raise RuntimeError(f"selected LR row ambiguity for {name}: {len(rows)}")
    return rows[0]


def final_steps(name: str, lr_payload: dict[str, object]) -> int:
    row = selected_lr_row(name, lr_payload)
    training_seconds = float(row["training_seconds"])
    setup_seconds = max(float(row["wall_seconds"]) - training_seconds, 0.0)
    usable_seconds = max(WALL_BUDGET - setup_seconds, training_seconds)
    examples_per_second = float(row["examples"]) / training_seconds
    return max(
        int(row["steps"]),
        math.floor(usable_seconds * examples_per_second / int(row["batch"])),
    )


def run_one(
    name: str,
    seed_label: str,
    *,
    train_seed: int,
    data_seed_offset: int,
    eval_seed: int,
    pilots: dict[str, object],
    lr_payload: dict[str, object],
    frontier_payload: dict[str, object],
    env: dict[str, str],
) -> dict[str, object]:
    selected_batches = pilots["selected"]  # type: ignore[index]
    batch = int(selected_batches[name]["batch"])  # type: ignore[index]
    microbatch = int(selected_batches[name]["encoder_microbatch"])  # type: ignore[index]
    configuration = frontier_configuration(name, frontier_payload)
    peak = configuration["peak_lr"]
    steps = final_steps(name, lr_payload)
    endpoint = START_STEP + steps
    warmup = max(1, round(steps * configuration["warmup_fraction"]))
    arm = RUN / "finals" / name / seed_label
    checkpoints = arm / "checkpoints"
    results = arm / "results"
    report_path = arm / "train_report.json"
    checkpoint = checkpoints / f"step_{endpoint}"
    metrics_path = results / f"step_{endpoint}" / "metrics.json"
    source = source_checkpoint(name)
    if not source.is_file():
        raise FileNotFoundError(source)
    if report_path.is_file():
        previous_report = json.loads(report_path.read_text())
        if int(previous_report.get("exit_status", 1)) != 0 or not checkpoint.is_file():
            report_path.unlink()
    if not report_path.is_file():
        command = [
            PYTHON,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "1",
            "--rdzv_backend=c10d",
            "--rdzv_endpoint=localhost:0",
            "--nnodes=1",
            "pretrain.py",
            "--config-name",
            train_config(name),
            f"data_paths=[{NVARC},{MEGA},{ARCGEN},{FORGE}]",
            "data_sampling_weights=[0.72,0.135,0.045,0.10]",
            "data_sampling_weight_unit=example",
            f"data_seed_offset={data_seed_offset}",
            "epochs=10",
            f"global_batch_size={batch}",
            f"max_steps={endpoint}",
            f"stop_after_steps={endpoint}",
            f"load_checkpoint={source}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={checkpoints}",
            "checkpoint_interval_steps=null",
            "checkpoint_keep=1",
            f"arch.support_codet5_model_path={model_path(name)}",
            f"arch.support_codet5_max_length={max_length(name)}",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            f"arch.support_codet5_attention_backend={attention_backend(name)}",
            *encoder_selection_overrides(by_name(name)),
            f"arch.support_codet5_encoder_microbatch_size={microbatch}",
            f"lr={peak}",
            f"lr_min_ratio={configuration['lr_min_ratio']}",
            f"lr_warmup_steps={warmup}",
            f"lr_schedule_offset_step={START_STEP}",
            f"lr_warmup_start_ratio={configuration['lr_min_ratio']}",
            f"weight_decay={configuration['weight_decay']}",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name=compute-matched-final-{name}-{seed_label}",
            "project_name=arc2026-drm-codet5-compute-match",
            f"seed={train_seed}",
        ]
        status, wall_seconds = stream_process(command, arm / "train.log", env)
        report = {
            "candidate": name,
            "seed_label": seed_label,
            "train_seed": train_seed,
            "data_seed_offset": data_seed_offset,
            "peak_lr": peak,
            "warmup_fraction": configuration["warmup_fraction"],
            "lr_min_ratio": configuration["lr_min_ratio"],
            "weight_decay": configuration["weight_decay"],
            "batch": batch,
            "encoder_microbatch": microbatch,
            "steps": steps,
            "examples": batch * steps,
            "exit_status": status,
            "target_wall_seconds": WALL_BUDGET,
            "wall_seconds": wall_seconds,
        }
        atomic_json(report_path, report)
        if status:
            raise RuntimeError(f"training failed for {name}:{seed_label}: {status}")
    report = json.loads(report_path.read_text())
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not metrics_path.is_file():
        command = [
            PYTHON,
            "-u",
            "evaluate_checkpoint.py",
            "--config-name",
            eval_config(name),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(results),
            "--step",
            str(endpoint),
            f"arch.support_codet5_model_path={model_path(name)}",
            f"arch.support_codet5_max_length={max_length(name)}",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            f"arch.support_codet5_attention_backend={attention_backend(name)}",
            *encoder_selection_overrides(by_name(name)),
            f"arch.support_codet5_encoder_microbatch_size={microbatch}",
            "global_batch_size=128",
            f"data_paths=[{FINAL_HOLDOUT}]",
            f"data_paths_test=[{FINAL_HOLDOUT}]",
            f"eval_seed={eval_seed}",
        ]
        status, _ = stream_process(command, arm / "eval.log", env)
        if status:
            raise RuntimeError(f"evaluation failed for {name}:{seed_label}: {status}")
    metrics = json.loads(metrics_path.read_text())["metrics"]
    wall = float(report["wall_seconds"])
    return {
        **report,
        "within_wall_tolerance": abs(wall - WALL_BUDGET) <= WALL_BUDGET * WALL_TOLERANCE,
        "pass_at_1": metrics["ARC/forge_probe/pass@1"],
        "pass_at_2": metrics["ARC/forge_probe/pass@2"],
        "pass_at_5": metrics["ARC/forge_probe/pass@5"],
        "pass_at_10": metrics["ARC/forge_probe/pass@10"],
        "pass_at_32": metrics["ARC/forge_probe/pass@32"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(metrics_path),
        "checkpoint_path": str(checkpoint),
    }


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for marker in ("FAILED", "COMPLETE", "NEEDS_TIME_RECALIBRATION"):
        path = RUN / marker
        if path.is_file():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    wait_for_complete(LR_RUN)
    wait_for_complete(POLICY_FRONTIER)
    pilots = json.loads((PILOTS / "summary.json").read_text())
    lr_payload = json.loads((LR_RUN / "summary.json").read_text())
    frontier_payload = json.loads((POLICY_FRONTIER / "finalists.json").read_text())
    finalists = policy_finalists(frontier_payload)
    split_manifest = json.loads((PROBE_SPLIT / "split_manifest.json").read_text())
    if (
        split_manifest.get("task_overlap") != 0
        or split_manifest.get("lr_tune", {}).get("count") != 32
        or split_manifest.get("final_holdout", {}).get("count") != 32
    ):
        raise RuntimeError("invalid LR/final task split manifest")
    validate_materialized_contract(FINAL_HOLDOUT, expected_tasks=32)
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": f"{XFORMERS}:{ROOT}",
            "PYTHONUNBUFFERED": "1",
            "DISABLE_COMPILE": "1",
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(BASE / "cache/huggingface"),
            "DRM_CODET5_LARGE_MODEL_PATH": str(LARGE_MODEL),
            "DRM_CODET5_MODEL_PATH": str(SMALL_MODEL),
        }
    )
    preliminary = [
        run_one(
            name,
            "seed42",
            train_seed=42,
            data_seed_offset=0,
            eval_seed=20260816,
            pilots=pilots,
            lr_payload=lr_payload,
            frontier_payload=frontier_payload,
            env=env,
        )
        for name in finalists
    ]
    preliminary_payload = {
        "format_version": 1,
        "status": "complete",
        "target_process_wall_seconds": WALL_BUDGET,
        "relative_tolerance": WALL_TOLERANCE,
        "task_disjoint_probe": True,
        "query_labels_used_for_training": False,
        "lr_selection_task_overlap": 0,
        "final_holdout_task_count": 32,
        "task_split_manifest": str(PROBE_SPLIT / "split_manifest.json"),
        "rows": preliminary,
    }
    atomic_json(RUN / "preliminary.json", preliminary_payload)
    if not all(row["within_wall_tolerance"] for row in preliminary):
        (RUN / "NEEDS_TIME_RECALIBRATION").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise RuntimeError("one or more preliminary finals missed wall-time tolerance")
    # Both policy-selected finalists receive both seeds. Inclusion came from
    # the paired frontier, not from this preliminary final seed.
    replication_candidates = list(finalists)
    (RUN / "replication_candidates.txt").write_text(
        "\n".join(replication_candidates) + "\n"
    )
    replications = [
        run_one(
            name,
            "seed43",
            train_seed=43,
            data_seed_offset=1,
            eval_seed=20260817,
            pilots=pilots,
            lr_payload=lr_payload,
            frontier_payload=frontier_payload,
            env=env,
        )
        for name in replication_candidates
    ]
    atomic_json(RUN / "replication.json", {"format_version": 1, "status": "complete", "rows": replications})
    if not all(row["within_wall_tolerance"] for row in replications):
        (RUN / "NEEDS_TIME_RECALIBRATION").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise RuntimeError("one or more replications missed wall-time tolerance")
    by_candidate: dict[str, list[dict[str, object]]] = {}
    for row in preliminary + replications:
        by_candidate.setdefault(str(row["candidate"]), []).append(row)
    aggregate = []
    for name in finalists:
        rows = by_candidate[name]
        aggregate.append(
            {
                "candidate": name,
                "replications": len(rows),
                **{
                    key: sum(float(row[key]) for row in rows) / len(rows)
                    for key in (
                        "pass_at_1",
                        "pass_at_2",
                        "pass_at_5",
                        "pass_at_10",
                        "pass_at_32",
                        "cell_accuracy",
                        "lm_loss",
                    )
                },
                "mean_wall_seconds": sum(float(row["wall_seconds"]) for row in rows) / len(rows),
                "checkpoint_paths": [row["checkpoint_path"] for row in rows],
                "metrics_paths": [row["metrics_path"] for row in rows],
            }
        )
    winner = max(aggregate, key=rank)
    name = str(winner["candidate"])
    canonical = next(row for row in preliminary if row["candidate"] == name)
    winner_payload = {
        "format_version": 1,
        "status": "complete",
        "policy_version": "architecture-frontier-v1",
        "track": "B",
        "claim_label": "disjoint-task-confirmed",
        "architecture_scaling_claim": False,
        "single_source_width": 1280,
        "policy_frontier": str(POLICY_FRONTIER / "finalists.json"),
        "screened_candidates": list(CANDIDATES),
        "eligible_candidates": list(finalists),
        "base_controls_eligible": False,
        "replications_per_candidate": 2,
        "lr_selection_task_overlap": 0,
        "final_holdout_task_count": 32,
        "task_split_manifest": str(PROBE_SPLIT / "split_manifest.json"),
        "selection_rank": ["mean_pass@2", "mean_pass@10", "mean_pass@1", "mean_cell_accuracy", "negative_mean_lm_loss"],
        "aggregate_candidates": aggregate,
        "winner": winner,
        "selected_batch": pilots["selected"][name]["batch"],
        "selected_encoder_microbatch": pilots["selected"][name]["encoder_microbatch"],
        "selected_peak_lr": frontier_configuration(name, frontier_payload)["peak_lr"],
        "frontier_configuration": frontier_configuration(name, frontier_payload),
        "encoder_layer_limit": layer_limit(name),
        "encoder_layer_indices": list(layer_indices(name)),
        "max_prompt_tokens": max_length(name),
        "attention_backend": attention_backend(name),
        "encoder_checkpoint_provenance": by_name(name).provenance,
        "edit_prior": by_name(name).edit_prior,
        "inherited_weights_reinitialized": False,
        "pretraining_authorized": False,
        "canonical_continuation_checkpoint": canonical["checkpoint_path"],
        "canonical_continuation_step": START_STEP + int(canonical["steps"]),
    }
    atomic_json(RUN / "winner.json", winner_payload)
    (RUN / "COMPLETE").write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} winner={RUN / 'winner.json'}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
