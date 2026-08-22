#!/usr/bin/env python3
"""Estimate a policy-aware local W1280 frontier after the broad LR shortlist."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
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
from scripts.prepare_codet5_policy_frontier_split import build_split
from scripts.split_drm_eval_pool import validate_materialized_contract


ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_policy_frontier_20260816")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
PILOTS = Path(os.environ.get("DRM_PILOT_RUN", str(EXPANDED_PILOTS)))
LR_RUN = Path(
    os.environ.get(
        "DRM_LR_RUN",
        str(BASE / "runs/drm_w1280_codet5_compute_match_lr_screen_20260816"),
    )
)
RUN = Path(
    os.environ.get(
        "DRM_POLICY_FRONTIER_RUN",
        str(BASE / "runs/drm_w1280_codet5_policy_frontier_20260816"),
    )
)
XFORMERS = BASE / "deps/xformers_0_0_30_torch270_cu128_20260816"
NVARC = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
PROBE_SPLIT = BASE / "data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816"
FRONTIER_SPLIT = PROBE_SPLIT / "policy_frontier_search_split_20260816"
SEARCH_A = FRONTIER_SPLIT / "search_a16"
SEARCH_B = FRONTIER_SPLIT / "search_b16"
DISCOVERY_WALL_SECONDS = float(os.environ.get("DRM_FRONTIER_DISCOVERY_SECONDS", "90"))
CONFIRM_WALL_SECONDS = float(os.environ.get("DRM_FRONTIER_CONFIRM_SECONDS", "300"))
CONFIGS_PER_HALF = int(os.environ.get("DRM_FRONTIER_CONFIGS_PER_HALF", "8"))
SEARCH_SEED = int(os.environ.get("DRM_FRONTIER_SEARCH_SEED", "20260816"))
CELL_EFFECT = float(os.environ.get("DRM_FRONTIER_CELL_EFFECT", "0.02"))
WALL_TOLERANCE = float(os.environ.get("DRM_FRONTIER_WALL_TOLERANCE", "0.22"))
EXPAND_LR_MIN_BOUNDARY = os.environ.get("DRM_FRONTIER_EXPAND_LR_MIN_BOUNDARY", "0") == "1"
EXPANDED_LR_MIN_LOW = float(os.environ.get("DRM_FRONTIER_EXPANDED_LR_MIN_LOW", "0.01"))
EXPANDED_LR_MIN_HIGH = float(os.environ.get("DRM_FRONTIER_EXPANDED_LR_MIN_HIGH", "0.15"))
ORIGINAL_LR_MIN_LOW = 0.10
ORIGINAL_LR_MIN_HIGH = 0.80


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


def environment() -> dict[str, str]:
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
        }
    )
    return env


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


def elapsed_training_seconds(path: Path) -> int | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    clean = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).replace("\r", "\n")
    rows = re.findall(r"\[(?:(\d+):)?(\d+):(\d+)<00:00", clean)
    if not rows:
        return None
    hours, minutes, seconds = rows[-1]
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)


def rank(row: dict[str, object], *, split: str = "aggregate") -> tuple[float, ...]:
    metrics = row[split] if split != "aggregate" else row
    assert isinstance(metrics, dict)
    return (
        float(metrics["pass_at_2"]),
        float(metrics["pass_at_10"]),
        float(metrics["pass_at_1"]),
        float(metrics["cell_accuracy"]),
        -float(metrics["lm_loss"]),
    )


def candidate_family(name: str) -> str:
    if name.startswith("code_layerdo_"):
        return "codet5_layerdrop"
    if name.startswith("longt5_layerdo_"):
        return "longt5_layerdrop"
    if name.startswith(("longt5_small_v2_", "longt5_base_")):
        return "longt5_intermediate"
    if name.startswith("codet5_base_v233_"):
        return "codet5_intermediate"
    if name.startswith("small_"):
        return "codet5_small"
    if name.startswith("large_"):
        return "codet5_large"
    raise ValueError(f"unclassified candidate: {name}")


def shortlist_families(lr_payload: dict[str, object]) -> list[str]:
    registered = {candidate.name for candidate in candidates()}
    selected = lr_payload.get("selected")
    if not isinstance(selected, dict) or set(selected) != registered:
        raise RuntimeError("completed LR payload does not cover the candidate registry")
    grouped: dict[str, list[str]] = {}
    for name in registered:
        grouped.setdefault(candidate_family(name), []).append(name)
    winners = []
    for family in sorted(grouped):
        winners.append(
            max(
                grouped[family],
                key=lambda name: tuple(float(value) for value in selected[name]["rank"]),
            )
        )
    return winners


def latin_hypercube(
    count: int,
    seed: int,
    half: str,
    *,
    lr_min_low: float = ORIGINAL_LR_MIN_LOW,
    lr_min_high: float = ORIGINAL_LR_MIN_HIGH,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    dimensions = {
        key: rng.sample(range(count), count) for key in ("peak_lr", "warmup_fraction", "lr_min_ratio", "weight_decay")
    }
    proposals = []
    for index in range(count):
        quantiles = {key: (dimensions[key][index] + rng.random()) / count for key in dimensions}
        peak_lr = math.exp(math.log(8.0e-6) + quantiles["peak_lr"] * (math.log(8.0e-5) - math.log(8.0e-6)))
        lr_min_ratio = math.exp(
            math.log(lr_min_low) + quantiles["lr_min_ratio"] * (math.log(lr_min_high) - math.log(lr_min_low))
        )
        weight_decay = math.exp(math.log(0.01) + quantiles["weight_decay"] * (math.log(0.30) - math.log(0.01)))
        proposals.append(
            {
                "id": f"{half}_{index:02d}",
                "proposal_half": half,
                "peak_lr": peak_lr,
                "warmup_fraction": 0.05 + 0.35 * quantiles["warmup_fraction"],
                "lr_min_ratio": lr_min_ratio,
                "weight_decay": weight_decay,
                "normalized_coordinates": quantiles,
            }
        )
    return proposals


def proposals(*, expand_lr_min_boundary: bool | None = None) -> list[dict[str, object]]:
    rows = [
        *latin_hypercube(CONFIGS_PER_HALF, SEARCH_SEED, "a"),
        *latin_hypercube(CONFIGS_PER_HALF, SEARCH_SEED + 1, "b"),
    ]
    if expand_lr_min_boundary is None:
        expand_lr_min_boundary = EXPAND_LR_MIN_BOUNDARY
    if expand_lr_min_boundary:
        rows.extend(
            [
                *latin_hypercube(
                    CONFIGS_PER_HALF,
                    SEARCH_SEED + 2,
                    "c",
                    lr_min_low=EXPANDED_LR_MIN_LOW,
                    lr_min_high=EXPANDED_LR_MIN_HIGH,
                ),
                *latin_hypercube(
                    CONFIGS_PER_HALF,
                    SEARCH_SEED + 3,
                    "d",
                    lr_min_low=EXPANDED_LR_MIN_LOW,
                    lr_min_high=EXPANDED_LR_MIN_HIGH,
                ),
            ]
        )
    return rows


def lr_reference(name: str, lr_payload: dict[str, object]) -> dict[str, object]:
    peak = float(lr_payload["selected"][name]["peak_lr"])  # type: ignore[index]
    rows = [
        row
        for row in lr_payload["rows"]  # type: ignore[index]
        if row["candidate"] == name and float(row["peak_lr"]) == peak
    ]
    if len(rows) != 1:
        raise RuntimeError(f"selected LR reference ambiguity for {name}: {len(rows)}")
    return rows[0]


def steps_for_budget(reference: dict[str, object], wall_budget: float) -> int:
    training = float(reference["training_seconds"])
    setup = max(float(reference["wall_seconds"]) - training, 0.0)
    usable = max(wall_budget - setup, 12.0)
    examples_per_second = float(reference["examples"]) / training
    return max(12, math.floor(usable * examples_per_second / int(reference["batch"])))


def cleanup_checkpoint(path: Path) -> None:
    resolved = path.resolve()
    if RUN.resolve() not in resolved.parents or not resolved.name.startswith("step_"):
        raise RuntimeError(f"refusing unexpected frontier checkpoint cleanup: {resolved}")
    if resolved.is_file():
        resolved.unlink()
    latest = resolved.parent / "latest_checkpoint.json"
    if latest.is_file():
        latest.unlink()


def metric_summary(metrics_path: Path) -> dict[str, float]:
    metrics = json.loads(metrics_path.read_text())["metrics"]
    return {
        "pass_at_1": float(metrics["ARC/forge_probe/pass@1"]),
        "pass_at_2": float(metrics["ARC/forge_probe/pass@2"]),
        "pass_at_5": float(metrics["ARC/forge_probe/pass@5"]),
        "pass_at_10": float(metrics["ARC/forge_probe/pass@10"]),
        "pass_at_32": float(metrics["ARC/forge_probe/pass@32"]),
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
    }


def run_trial(
    name: str,
    proposal: dict[str, object],
    *,
    stage: str,
    wall_budget: float,
    pilots: dict[str, object],
    lr_payload: dict[str, object],
    env: dict[str, str],
) -> dict[str, object]:
    candidate = by_name(name)
    selected = pilots["selected"][name]  # type: ignore[index]
    batch = int(selected["batch"])
    microbatch = int(selected["encoder_microbatch"])
    steps = steps_for_budget(lr_reference(name, lr_payload), wall_budget)
    endpoint = START_STEP + steps
    warmup = max(1, round(steps * float(proposal["warmup_fraction"])))
    arm = RUN / stage / name / str(proposal["id"])
    checkpoints = arm / "checkpoints"
    checkpoint = checkpoints / f"step_{endpoint}"
    report_path = arm / "train_report.json"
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
            candidate.train_config,
            f"data_paths=[{NVARC},{MEGA},{ARCGEN},{FORGE}]",
            "data_sampling_weights=[0.72,0.135,0.045,0.10]",
            "data_sampling_weight_unit=example",
            "data_seed_offset=0",
            "epochs=10",
            f"global_batch_size={batch}",
            f"max_steps={endpoint}",
            f"stop_after_steps={endpoint}",
            f"load_checkpoint={candidate.source_checkpoint}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={checkpoints}",
            "checkpoint_interval_steps=null",
            "checkpoint_keep=1",
            f"arch.support_codet5_model_path={candidate.model_path}",
            f"arch.support_codet5_max_length={candidate.max_prompt_tokens}",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            f"arch.support_codet5_attention_backend={candidate.attention_backend}",
            *encoder_selection_overrides(candidate),
            f"arch.support_codet5_encoder_microbatch_size={microbatch}",
            f"lr={proposal['peak_lr']}",
            f"lr_min_ratio={proposal['lr_min_ratio']}",
            f"lr_warmup_steps={warmup}",
            f"lr_schedule_offset_step={START_STEP}",
            f"lr_warmup_start_ratio={proposal['lr_min_ratio']}",
            f"weight_decay={proposal['weight_decay']}",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name=policy-frontier-{stage}-{name}-{proposal['id']}",
            "project_name=arc2026-drm-codet5-policy-frontier",
            "seed=42",
        ]
        status, wall_seconds = stream_process(command, arm / "train.log", env)
        training_seconds = elapsed_training_seconds(arm / "train.log")
        report = {
            "candidate": name,
            "stage": stage,
            "proposal": proposal,
            "batch": batch,
            "encoder_microbatch": microbatch,
            "steps": steps,
            "examples": batch * steps,
            "target_wall_seconds": wall_budget,
            "wall_seconds": wall_seconds,
            "training_seconds": training_seconds,
            "exit_status": status,
        }
        atomic_json(report_path, report)
        if status:
            raise RuntimeError(f"frontier training failed for {name}:{proposal['id']}")
    report = json.loads(report_path.read_text())
    metric_paths = {
        split_name: arm / f"results_{split_name}" / f"step_{endpoint}" / "metrics.json"
        for split_name in ("search_a", "search_b")
    }
    if any(not path.is_file() for path in metric_paths.values()) and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    split_metrics: dict[str, dict[str, float]] = {}
    for split_name, dataset, eval_seed in (
        ("search_a", SEARCH_A, 20260816),
        ("search_b", SEARCH_B, 20260817),
    ):
        results = arm / f"results_{split_name}"
        metrics_path = metric_paths[split_name]
        if not metrics_path.is_file():
            command = [
                PYTHON,
                "-u",
                "evaluate_checkpoint.py",
                "--config-name",
                candidate.eval_config,
                "--checkpoint",
                str(checkpoint),
                "--output-dir",
                str(results),
                "--step",
                str(endpoint),
                f"arch.support_codet5_model_path={candidate.model_path}",
                f"arch.support_codet5_max_length={candidate.max_prompt_tokens}",
                "arch.support_codet5_prompt_format=legacy",
                "arch.support_codet5_truncation_side=left",
                "arch.support_codet5_sort_by_length=true",
                f"arch.support_codet5_attention_backend={candidate.attention_backend}",
                *encoder_selection_overrides(candidate),
                f"arch.support_codet5_encoder_microbatch_size={microbatch}",
                f"global_batch_size={min(128, batch)}",
                f"data_paths=[{dataset}]",
                f"data_paths_test=[{dataset}]",
                f"eval_seed={eval_seed}",
            ]
            status, _ = stream_process(command, arm / f"eval_{split_name}.log", env)
            if status:
                raise RuntimeError(f"frontier evaluation failed for {name}:{proposal['id']}:{split_name}")
        split_metrics[split_name] = metric_summary(metrics_path)
    if checkpoint.is_file():
        cleanup_checkpoint(checkpoint)
    aggregate = {
        key: sum(split_metrics[split][key] for split in split_metrics) / 2.0 for key in split_metrics["search_a"]
    }
    return {
        **report,
        **aggregate,
        "search_a": split_metrics["search_a"],
        "search_b": split_metrics["search_b"],
        "within_wall_tolerance": abs(float(report["wall_seconds"]) - wall_budget) <= wall_budget * WALL_TOLERANCE,
        "checkpoint_removed_after_evaluation": True,
    }


def practical_agreement(first: dict[str, object], second: dict[str, object], *, split: str = "aggregate") -> bool:
    if first["candidate"] == second["candidate"]:
        return True
    left = first if split == "aggregate" else first[split]
    right = second if split == "aggregate" else second[split]
    assert isinstance(left, dict) and isinstance(right, dict)
    exact_keys = ("pass_at_2", "pass_at_10", "pass_at_1")
    exact_tie = all(float(left[key]) == float(right[key]) for key in exact_keys)
    return exact_tie and abs(float(left["cell_accuracy"]) - float(right["cell_accuracy"])) < CELL_EFFECT


def frontier_shift_below_effect(first: dict[str, object], second: dict[str, object]) -> bool:
    # `first` is the established frontier and `second` is the best newly
    # sampled row. A worse new row does not move the frontier: only a
    # lexicographic exact-metric gain or a cell-accuracy improvement at least
    # as large as the SOEI means the doubling has not converged.
    for key in ("pass_at_2", "pass_at_10", "pass_at_1"):
        established = float(first[key])
        new = float(second[key])
        if new > established:
            return False
        if new < established:
            return True
    return (float(second["cell_accuracy"]) - float(first["cell_accuracy"])) < CELL_EFFECT


def boundary_dimensions(row: dict[str, object], *, expanded_lr_min_boundary: bool | None = None) -> list[str]:
    proposal = row["proposal"]
    assert isinstance(proposal, dict)
    stored_coordinates = proposal["normalized_coordinates"]
    assert isinstance(stored_coordinates, dict)
    coordinates = {key: float(value) for key, value in stored_coordinates.items()}
    if expanded_lr_min_boundary is None:
        expanded_lr_min_boundary = EXPAND_LR_MIN_BOUNDARY
    if expanded_lr_min_boundary:
        # The original a/b proposals store their lr_min_ratio quantile relative
        # to [0.10, 0.80], while c/d store it relative to [0.01, 0.15]. Once
        # both batches are present, judge the absolute value against the union
        # [0.01, 0.80] so the former 0.10 edge correctly becomes interior.
        low = min(ORIGINAL_LR_MIN_LOW, EXPANDED_LR_MIN_LOW)
        high = max(ORIGINAL_LR_MIN_HIGH, EXPANDED_LR_MIN_HIGH)
        value = float(proposal["lr_min_ratio"])
        coordinates["lr_min_ratio"] = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
    return [key for key, value in coordinates.items() if value <= 0.05 or value >= 0.95]


def confirmation_candidates(
    discovery: list[dict[str, object]],
    previous_confirmations: list[dict[str, object]],
    name: str,
    historical_proposal_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    """Retain the confirmed incumbent when an expanded discovery batch arrives."""

    family_rows = sorted(
        (row for row in discovery if row["candidate"] == name),
        key=rank,
        reverse=True,
    )[:2]
    prior_rows = [row for row in previous_confirmations if row.get("candidate") == name]
    if prior_rows:
        family_rows.append(max(prior_rows, key=rank))
    if historical_proposal_ids:
        family_rows.extend(
            row
            for row in discovery
            if row["candidate"] == name
            and isinstance(row.get("proposal"), dict)
            and row["proposal"].get("id") in historical_proposal_ids
        )
    unique: dict[str, dict[str, object]] = {}
    for row in family_rows:
        proposal = row.get("proposal")
        if not isinstance(proposal, dict) or not isinstance(proposal.get("id"), str):
            raise RuntimeError(f"invalid confirmation proposal for {name}")
        unique[str(proposal["id"])] = row
    return list(unique.values())


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for marker in ("FAILED", "COMPLETE", "NEEDS_SEARCH_EXPANSION", "NEEDS_TIME_RECALIBRATION"):
        path = RUN / marker
        if path.is_file():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    wait_for_complete(LR_RUN)
    split = build_split(PROBE_SPLIT / "lr_tune32", FRONTIER_SPLIT, seed=SEARCH_SEED)
    if split["task_overlap"] != 0:
        raise RuntimeError("policy frontier search halves overlap")
    validate_materialized_contract(SEARCH_A, expected_tasks=16)
    validate_materialized_contract(SEARCH_B, expected_tasks=16)
    pilots = json.loads((PILOTS / "summary.json").read_text())
    lr_payload = json.loads((LR_RUN / "summary.json").read_text())
    shortlist = shortlist_families(lr_payload)
    proposal_rows = proposals()
    env = environment()
    discovery = [
        run_trial(
            name,
            proposal,
            stage="discovery",
            wall_budget=DISCOVERY_WALL_SECONDS,
            pilots=pilots,
            lr_payload=lr_payload,
            env=env,
        )
        for proposal in proposal_rows
        for name in shortlist
    ]
    atomic_json(
        RUN / "discovery.json",
        {
            "format_version": 1,
            "status": "complete",
            "shortlist": shortlist,
            "proposals": proposal_rows,
            "rows": discovery,
        },
    )
    if not all(bool(row["within_wall_tolerance"]) for row in discovery):
        (RUN / "NEEDS_TIME_RECALIBRATION").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise RuntimeError("one or more discovery trials missed wall-time tolerance")

    proposal_batches = sorted({str(row["proposal"]["proposal_half"]) for row in discovery})
    batch_best: dict[str, dict[str, object]] = {}
    for batch_name in proposal_batches:
        rows = [row for row in discovery if row["proposal"]["proposal_half"] == batch_name]
        batch_best[batch_name] = max(rows, key=rank)
    comparison_batches = proposal_batches[-2:]
    proposal_batches_agree = practical_agreement(batch_best[comparison_batches[0]], batch_best[comparison_batches[1]])
    pre_expansion_best = max(
        (row for row in discovery if row["proposal"]["proposal_half"] in {"a", "b"}),
        key=rank,
    )
    expansion_rows = [row for row in discovery if row["proposal"]["proposal_half"] not in {"a", "b"}]
    expansion_best = max(expansion_rows, key=rank) if expansion_rows else None
    search_doubling_converged = expansion_best is None or frontier_shift_below_effect(
        pre_expansion_best, expansion_best
    )

    previous_confirmations: list[dict[str, object]] = []
    previous_confirmation_path = RUN / "confirmation.json"
    if previous_confirmation_path.is_file():
        previous_payload = json.loads(previous_confirmation_path.read_text())
        rows = previous_payload.get("rows")
        if isinstance(rows, list):
            previous_confirmations = [row for row in rows if isinstance(row, dict)]
    confirmations = []
    for name in shortlist:
        historical_proposal_ids = {
            arm.name
            for arm in (RUN / "confirmation" / name).glob("*")
            if (arm / "train_report.json").is_file()
            and any((arm / "results_search_a").glob("*/metrics.json"))
            and any((arm / "results_search_b").glob("*/metrics.json"))
        }
        family_rows = confirmation_candidates(
            discovery,
            previous_confirmations,
            name,
            historical_proposal_ids,
        )
        confirmations.extend(
            run_trial(
                name,
                row["proposal"],
                stage="confirmation",
                wall_budget=CONFIRM_WALL_SECONDS,
                pilots=pilots,
                lr_payload=lr_payload,
                env=env,
            )
            for row in family_rows
        )
    atomic_json(
        RUN / "confirmation.json",
        {"format_version": 1, "status": "complete", "rows": confirmations},
    )
    if not all(bool(row["within_wall_tolerance"]) for row in confirmations):
        (RUN / "NEEDS_TIME_RECALIBRATION").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise RuntimeError("one or more confirmation trials missed wall-time tolerance")

    best_by_family = [max((row for row in confirmations if row["candidate"] == name), key=rank) for name in shortlist]
    ordered = sorted(best_by_family, key=rank, reverse=True)
    primary, backup = ordered[:2]
    search_a_winner = max(best_by_family, key=lambda row: rank(row, split="search_a"))
    search_b_winner = max(best_by_family, key=lambda row: rank(row, split="search_b"))
    evaluation_halves_agree = practical_agreement(
        search_a_winner, search_b_winner, split="search_a"
    ) and practical_agreement(search_a_winner, search_b_winner, split="search_b")
    boundaries = {str(row["candidate"]): boundary_dimensions(row) for row in best_by_family}
    stable = (
        proposal_batches_agree
        and evaluation_halves_agree
        and search_doubling_converged
        and not boundaries[str(primary["candidate"])]
    )
    payload = {
        "format_version": 1,
        "policy_version": "architecture-frontier-v1",
        "track": "B",
        "claim_label": "smooth-metric-promising",
        "architecture_scaling_claim": False,
        "single_source_width": 1280,
        "shortlist": shortlist,
        "proposal_batch_winners": batch_best,
        "proposal_batches_agree_practically": proposal_batches_agree,
        # Compatibility aliases for the original two-batch frontier reader.
        "proposal_half_winners": batch_best,
        "proposal_halves_agree_practically": proposal_batches_agree,
        "boundary_expansion_enabled": bool(expansion_rows),
        "pre_expansion_best": pre_expansion_best,
        "expansion_best": expansion_best,
        "search_doubling_converged": search_doubling_converged,
        "search_a_winner": search_a_winner,
        "search_b_winner": search_b_winner,
        "evaluation_halves_agree_practically": evaluation_halves_agree,
        "best_by_family": best_by_family,
        "boundary_dimensions": boundaries,
        "primary": primary,
        "uncertainty_backup": backup,
        "finalists": [primary["candidate"], backup["candidate"]],
        "cell_smallest_effect_of_interest": CELL_EFFECT,
        "pretraining_authorized": False,
        "status": "complete" if stable else "needs_search_expansion",
    }
    atomic_json(RUN / "frontier.json", payload)
    if not stable:
        (RUN / "NEEDS_SEARCH_EXPANSION").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        return
    atomic_json(RUN / "finalists.json", payload)
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
