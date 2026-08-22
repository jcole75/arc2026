#!/usr/bin/env python3
"""Resume long pretraining from the canonical compute-matched winner."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.codet5_compute_match_registry import (
    BASE,
    by_name,
    encoder_selection_overrides,
)
import torch


ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_compute_match_20260816")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
FINALS = Path(os.environ.get("DRM_FINALS_RUN", str(BASE / "runs/drm_w1280_codet5_compute_matched_finals_20260816")))
POLICY_APPROVAL = Path(
    os.environ.get(
        "DRM_POLICY_PRETRAIN_APPROVAL",
        str(FINALS / "pretraining_approval.json"),
    )
)
DATA_MIX_DECISION = Path(
    os.environ.get(
        "DRM_DATA_MIX_DECISION",
        str(FINALS / "data_mix_decision.json"),
    )
)
THROUGHPUT_SELECTION = Path(
    os.environ.get(
        "DRM_WINNER_THROUGHPUT_SELECTION",
        str(FINALS / "pretraining_throughput_selection.json"),
    )
)
LARGE_MODEL = BASE / "models/codet5_large_20260815"
SMALL_MODEL = BASE / "models/codet5_small_exact_kaggle_input_20260816"
XFORMERS = BASE / "deps/xformers_0_0_30_torch270_cu128_20260816"
NVARC = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
ORIGINAL_CLEAN = BASE / "data/nvarc_original_parent_clean_full_20260817/nvarc_original"
BASE_STEP = 1_600_000
SECOND_PASS_EXAMPLES = 1_600_000 * 128
WARMUP_EXAMPLES = 1_000 * 128


def wait_for_winner() -> dict[str, object]:
    while not (FINALS / "COMPLETE").is_file():
        if (FINALS / "FAILED").is_file():
            raise RuntimeError(f"compute-matched finals failed: {FINALS}")
        time.sleep(30)
    payload = json.loads((FINALS / "winner.json").read_text())
    required = {
        "status": "complete",
        "base_controls_eligible": False,
        "inherited_weights_reinitialized": False,
    }
    for key, expected in required.items():
        if payload.get(key) != expected:
            raise RuntimeError(f"invalid winner manifest: {key}={payload.get(key)!r}")
    return payload


def candidate_name(payload: dict[str, object]) -> str:
    winner = payload.get("winner")
    if not isinstance(winner, dict) or not isinstance(winner.get("candidate"), str):
        raise RuntimeError("winner manifest has no candidate")
    return winner["candidate"]


def selected_encoder_microbatch(
    *, candidate: str, global_batch_size: int, default: int
) -> tuple[int, dict[str, object] | None]:
    """Apply a mechanics-only encoder microbatch choice without changing SGD batch."""
    if not THROUGHPUT_SELECTION.is_file():
        return default, None
    payload = json.loads(THROUGHPUT_SELECTION.read_text())
    required = {
        "status": "approved",
        "candidate": candidate,
        "global_batch_size": global_batch_size,
        "preserves_tuned_global_batch": True,
        "inherited_weights_reinitialized": False,
    }
    for key, expected in required.items():
        if payload.get(key) != expected:
            raise RuntimeError(
                f"invalid throughput selection: {key}={payload.get(key)!r}"
            )
    microbatch = int(payload["encoder_microbatch_size"])
    if microbatch < 1 or microbatch > global_batch_size:
        raise RuntimeError("throughput selection encoder microbatch is out of range")
    if float(payload["peak_reserved_gib"]) > float(payload["headroom_gib"]):
        raise RuntimeError("throughput selection violates its GH200 headroom rule")
    return microbatch, payload


def require_policy_approval(payload: dict[str, object]) -> dict[str, object]:
    """Require an explicit single-scale exception before long pretraining."""
    if not POLICY_APPROVAL.is_file():
        raise RuntimeError(f"policy gate is closed: missing explicit pretraining approval at {POLICY_APPROVAL}")
    approval = json.loads(POLICY_APPROVAL.read_text())
    expected = {
        "policy_version": "architecture-frontier-v1",
        "track": "B",
        "decision": "explicit_single_scale_risk_exception",
        "pretraining_authorized": True,
        "architecture_scaling_claim": False,
        "inherited_weights_reinitialized": False,
    }
    for key, value in expected.items():
        if approval.get(key) != value:
            raise RuntimeError(f"invalid policy pretraining approval: {key}={approval.get(key)!r}")
    if approval.get("candidate") != candidate_name(payload):
        raise RuntimeError("policy approval candidate does not match final winner")
    if approval.get("winner_manifest") != str(FINALS / "winner.json"):
        raise RuntimeError("policy approval does not name the canonical winner manifest")
    return approval


def require_data_mix_decision() -> dict[str, object]:
    if not DATA_MIX_DECISION.is_file():
        raise RuntimeError(f"data gate is closed: missing parent-clean mixture decision at {DATA_MIX_DECISION}")
    decision = json.loads(DATA_MIX_DECISION.read_text())
    expected = {
        "status": "complete",
        "lineage_policy": "parent-clean-encoder-clean-v1",
        "data_sampling_weight_unit": "example",
    }
    for key, value in expected.items():
        if decision.get(key) != value:
            raise RuntimeError(f"invalid data mixture decision: {key}={decision.get(key)!r}")
    paths = decision.get("data_paths")
    weights = decision.get("data_sampling_weights")
    safe_paths = ["nvarc_v2", "arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"]
    promoted_paths = [
        "nvarc_v2",
        "nvarc_original_parent_clean",
        "arc_mega_8m",
        "arc_gen_v2",
        "concept_forge_train_safe",
    ]
    if paths not in (safe_paths, promoted_paths):
        raise RuntimeError(f"unexpected data path policy: {paths!r}")
    if not isinstance(weights, list) or len(weights) != len(paths):
        raise RuntimeError("data mixture weights do not match paths")
    if any(float(weight) < 0 for weight in weights) or not math.isclose(
        sum(float(weight) for weight in weights), 1.0, abs_tol=1e-9
    ):
        raise RuntimeError("data mixture weights must be nonnegative and sum to one")
    promoted = bool(decision.get("original_nvarc_promoted"))
    if promoted != (paths == promoted_paths):
        raise RuntimeError("parent-clean promotion flag does not match data paths")
    return decision


def resolved_data_mix(decision: dict[str, object]) -> tuple[list[Path], list[float]]:
    roots = {
        "nvarc_v2": NVARC,
        "nvarc_original_parent_clean": ORIGINAL_CLEAN,
        "arc_mega_8m": MEGA,
        "arc_gen_v2": ARCGEN,
        "concept_forge_train_safe": FORGE,
    }
    names = decision["data_paths"]
    weights = decision["data_sampling_weights"]
    assert isinstance(names, list) and isinstance(weights, list)
    paths = [roots[str(name)] for name in names]
    missing = [path for path in paths if not (path / "train/dataset.json").is_file()]
    if missing:
        raise RuntimeError(f"mixture data paths are not materialized: {missing}")
    return paths, [float(weight) for weight in weights]


def train_config(name: str) -> str:
    return by_name(name).train_config


def model_path(name: str) -> Path:
    return by_name(name).model_path


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_optimizer_checkpoint(path: Path) -> tuple[bool, int]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False, -1
    step = int(payload.get("step", -1))
    states = payload.get("optimizer_state_dicts")
    valid = bool(states and states[0].get("state")) and step >= BASE_STEP
    del payload
    return valid, step


def latest_checkpoint(source: Path, checkpoint_root: Path, target: int) -> tuple[Path, int]:
    candidates = [(int(source.name.removeprefix("step_")), source)]
    for path in checkpoint_root.glob("step_*"):
        match = re.fullmatch(r"step_(\d+)", path.name)
        if match and int(match.group(1)) <= target:
            candidates.append((int(match.group(1)), path))
    for expected_step, path in sorted(candidates, reverse=True):
        valid, actual_step = valid_optimizer_checkpoint(path)
        if valid and actual_step == expected_step:
            return path, actual_step
    raise RuntimeError("no valid optimizer-bearing winner checkpoint")


def main() -> None:
    winner = wait_for_winner()
    name = candidate_name(winner)
    policy_approval = require_policy_approval(winner)
    data_mix_decision = require_data_mix_decision()
    data_paths, data_weights = resolved_data_mix(data_mix_decision)
    batch = int(winner["selected_batch"])
    original_microbatch = int(winner["selected_encoder_microbatch"])
    microbatch, throughput_selection = selected_encoder_microbatch(
        candidate=name,
        global_batch_size=batch,
        default=original_microbatch,
    )
    peak_lr = float(winner["selected_peak_lr"])
    layer_limit = int(winner["encoder_layer_limit"])
    layer_indices = tuple(int(index) for index in winner["encoder_layer_indices"])
    if layer_indices != by_name(name).encoder_layer_indices:
        raise RuntimeError("winner encoder layer indices do not match registry")
    max_tokens = int(winner["max_prompt_tokens"])
    source = Path(str(winner["canonical_continuation_checkpoint"]))
    source_step = int(winner["canonical_continuation_step"])
    if source.name != f"step_{source_step}" or not source.is_file():
        raise RuntimeError(f"winner checkpoint mismatch: {source} step={source_step}")
    valid, checkpoint_step = valid_optimizer_checkpoint(source)
    if not valid or checkpoint_step != source_step:
        raise RuntimeError("canonical winner checkpoint does not preserve optimizer state")
    target_step = BASE_STEP + math.ceil(SECOND_PASS_EXAMPLES / batch)
    if source_step >= target_step:
        raise RuntimeError("compute winner already exceeds the long example budget")
    warmup_steps = math.ceil(WARMUP_EXAMPLES / batch)
    model = model_path(name)
    attention_backend = by_name(name).attention_backend
    run_id = f"drm_w1280_{name}_compute_winner_second_epoch_20260817"
    run = BASE / "runs" / run_id
    checkpoint_root = BASE / "checkpoints" / run_id
    run.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    lock = (run / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    protocol_path = run / "protocol.json"
    if not protocol_path.is_file():
        protocol = {
            "format_version": 1,
            "status": "running",
            "selected_by": str(FINALS / "winner.json"),
            "policy_pretraining_approval": str(POLICY_APPROVAL),
            "policy_pretraining_approval_payload": policy_approval,
            "data_mix_decision": str(DATA_MIX_DECISION),
            "data_mix_decision_payload": data_mix_decision,
            "architecture_scaling_claim": False,
            "compute_matched_candidate": name,
            "base_controls_eligible": False,
            "source_checkpoint": str(source),
            "source_checkpoint_sha256": sha256(source),
            "source_step": source_step,
            "target_step": target_step,
            "global_batch_size": batch,
            "encoder_microbatch_size": microbatch,
            "original_selected_encoder_microbatch_size": original_microbatch,
            "pretraining_throughput_selection": (
                str(THROUGHPUT_SELECTION) if throughput_selection is not None else None
            ),
            "pretraining_throughput_selection_payload": throughput_selection,
            "encoder_layer_limit": layer_limit,
            "encoder_layer_indices": list(layer_indices),
            "support_max_tokens": max_tokens,
            "attention_backend": attention_backend,
            "encoder_checkpoint_provenance": by_name(name).provenance,
            "selected_peak_lr": peak_lr,
            "lr_start_and_final": 6.0e-6,
            "continuation_local_warmup_steps": warmup_steps,
            "continuation_local_warmup_examples": warmup_steps * batch,
            "optimizer_state_resumed": True,
            "inherited_weights_reinitialized": False,
            "data_paths": [str(path) for path in data_paths],
            "data_sampling_weights": data_weights,
            "data_sampling_weight_unit": "example",
            "total_second_pass_example_budget": SECOND_PASS_EXAMPLES,
            "canonical_research_examples_already_consumed": (source_step - BASE_STEP) * batch,
            "seed": 42,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        atomic_json(protocol_path, protocol)
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": f"{XFORMERS}:{ROOT}",
            "PYTHONUNBUFFERED": "1",
            "DISABLE_COMPILE": "1",
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(BASE / "cache/huggingface"),
            "DRM_CODET5_LARGE_MODEL_PATH": str(LARGE_MODEL),
            "DRM_CODET5_MODEL_PATH": str(SMALL_MODEL),
            "WANDB_MODE": "online" if env.get("WANDB_API_KEY") else "disabled",
            "WANDB_PROJECT": "arc2026-drm-pretrain-codet5-compute-winner",
            "WANDB_RUN_ID": run_id,
            "WANDB_RESUME": "allow",
            "WANDB_RUN_GROUP": run_id,
            "WANDB_DIR": str(run / "wandb"),
        }
    )
    (run / "wandb").mkdir(exist_ok=True)
    log_path = run / "run.log"
    (run / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    attempts = 0
    data_paths_override = ",".join(str(path) for path in data_paths)
    data_weights_override = ",".join(f"{weight:.9g}" for weight in data_weights)
    while attempts < 100:
        load, step = latest_checkpoint(source, checkpoint_root, target_step)
        if step == target_step:
            break
        data_offset = step - BASE_STEP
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
            f"data_paths=[{data_paths_override}]",
            f"data_sampling_weights=[{data_weights_override}]",
            "data_sampling_weight_unit=example",
            f"data_seed_offset={data_offset}",
            "epochs=10",
            f"global_batch_size={batch}",
            f"max_steps={target_step}",
            f"stop_after_steps={target_step}",
            f"load_checkpoint={load}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={checkpoint_root}",
            "checkpoint_interval_steps=25000",
            "checkpoint_keep=80",
            f"arch.support_codet5_model_path={model}",
            f"arch.support_codet5_max_length={max_tokens}",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            f"arch.support_codet5_attention_backend={attention_backend}",
            *encoder_selection_overrides(by_name(name)),
            f"arch.support_codet5_encoder_microbatch_size={microbatch}",
            f"lr={peak_lr}",
            f"lr_min_ratio={6.0e-6 / peak_lr}",
            f"lr_warmup_steps={warmup_steps}",
            f"lr_schedule_offset_step={source_step}",
            f"lr_warmup_start_ratio={6.0e-6 / peak_lr}",
            "weight_decay=0.1",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name={run_id}",
            "project_name=arc2026-drm-pretrain-codet5-compute-winner",
            "seed=42",
        ]
        with log_path.open("a", encoding="utf-8") as log:
            timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            log.write(f"[{timestamp}] attempt={attempts + 1} resume={step} target={target_step}\n")
            log.flush()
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
        if status == 0:
            continue
        attempts += 1
        time.sleep(60)
    terminal = checkpoint_root / f"step_{target_step}"
    if not terminal.is_file():
        raise RuntimeError("long winner pretraining exhausted restart attempts")
    valid, step = valid_optimizer_checkpoint(terminal)
    if not valid or step != target_step:
        raise RuntimeError("terminal winner checkpoint is invalid")
    atomic_json(
        run / "terminal_report.json",
        {"status": "complete", "step": step, "checkpoint": str(terminal), "sha256": sha256(terminal)},
    )
    (run / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    main()
