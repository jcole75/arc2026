#!/usr/bin/env python3
"""Prepare the bounded full-Qwen3-4B NVARC-to-Uno teacher gate.

This is a CPU/read-only preflight and fixture writer.  It never imports CUDA,
loads model weights, downloads files, trains, or starts a Uno engine.  It binds
the already verified local checkpoint/source receipts and writes a fresh plan
plus train-only leave-one-out fixtures for the root launcher to review.

The current NVARC three-item profile did not export a post-TTT adapter.  The
plan therefore records the exact adapter-export contract instead of silently
using the separate rank-8 proposal adapter as the teacher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_OUTPUT = RUN_BASE / "nvarc_uno_full4b_teacher_gate_20260909_prepared"
DEFAULT_CHALLENGES = ROOT / "eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json"
DEFAULT_MODEL = Path("/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle")
DEFAULT_AR_PLAN = RUN_BASE / "nvarc_uno_ar_canary_20260909_retry2/PLAN.json"
DEFAULT_UNO_SOURCE = RUN_BASE / "uno_ttt_tiny_gpu_gate_20260909_r2/source"
DEFAULT_UNO_MANIFEST = RUN_BASE / "uno_ttt_tiny_gpu_gate_20260909_r2/SOURCE_MANIFEST.json"
DEFAULT_PROPOSAL = RUN_BASE / "nvarc_uno_bf16_canary_20260909/adapter"
DEFAULT_PROPOSAL_RESULT = RUN_BASE / "nvarc_uno_bf16_canary_20260909/canary_result.json"
DEFAULT_PROFILE3_ROOT = RUN_BASE / "uno_nvarc_qwen3_4b_stage_profile3_20260908"
DEFAULT_PROFILE3_SUMMARY = DEFAULT_PROFILE3_ROOT / "summary.json"
DEFAULT_PROFILE3_EXTRACT = RUN_BASE / "uno_nvarc_qwen3_4b_stage_profile3_20260908.extract/arc_solver.py"
DEFAULT_NVARC_SOURCE = ROOT / "external/nvarc_notebook/arc_solver.py"
DEFAULT_NVARC_RUNTIME = ROOT / "work/runtime/nvarc93k-kaggle2025-py311/venv/bin/python"
DEFAULT_UNO_RUNTIME = ROOT / "work/runtime/uno-feasibility-20260908/bin/python"

TASKS = ("8e5c0c38", "6e4f6532", "aa4ec2a5")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class PrepError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise PrepError(f"missing {label}: {path}")
    return path


def require_dir(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise PrepError(f"missing {label}: {path}")
    return path


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrepError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PrepError(f"{label} is not a JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def model_binding(model: Path, ar_plan: dict[str, Any]) -> dict[str, Any]:
    config_path = require_file(model / "config.json", "model config")
    index_path = require_file(model / "model.safetensors.index.json", "model index")
    config = read_json(config_path, "model config")
    index = read_json(index_path, "model index")
    if config.get("architectures") != ["Qwen3ForCausalLM"]:
        raise PrepError(f"unexpected model architecture: {config.get('architectures')!r}")
    if config.get("vocab_size") != 16 or config.get("torch_dtype") != "bfloat16":
        raise PrepError("full4B gate requires the local vocab16 BF16 checkpoint")
    if int(config.get("num_hidden_layers", 0)) != 36:
        raise PrepError("unexpected Qwen3-4B layer count")
    if config.get("quantization_config") is not None:
        raise PrepError("checkpoint config unexpectedly declares quantization")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise PrepError("model index has no weight_map")
    shard_names = sorted(set(str(value) for value in weight_map.values()))
    if shard_names != ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]:
        raise PrepError(f"unexpected model shards: {shard_names!r}")

    declared = ar_plan.get("model_files_sha256")
    if not isinstance(declared, dict):
        raise PrepError("prior AR plan has no model_files_sha256 receipt")
    required = {
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    missing = sorted(required - set(declared))
    if missing:
        raise PrepError(f"prior AR receipt omits model files: {missing}")
    files: dict[str, Any] = {}
    for name in sorted(required):
        path = require_file(model / name, f"model file {name}")
        # Reuse the existing verified shard hashes.  This preflight deliberately
        # does not reread multi-gigabyte weights from the 8T disk.
        files[name] = {
            "path": str(path),
            "sha256_from_prior_ar_plan": str(declared[name]),
            "bytes": path.stat().st_size,
        }
    return {
        "path": str(model),
        "architecture": config["architectures"],
        "vocab_size": int(config["vocab_size"]),
        "hidden_size": int(config["hidden_size"]),
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "base_dtype": config["torch_dtype"],
        "quantization_config_present": False,
        "files": files,
        "prior_ar_plan": str(DEFAULT_AR_PLAN),
    }


def build_train_only_fixtures(challenges: dict[str, Any]) -> list[dict[str, Any]]:
    """Make leave-one-out fixtures using only training pairs from the panel."""
    fixtures: list[dict[str, Any]] = []
    for task_id in TASKS:
        task = challenges.get(task_id)
        if not isinstance(task, dict):
            raise PrepError(f"missing selected task in challenges: {task_id}")
        train = task.get("train")
        if not isinstance(train, list) or len(train) < 2:
            raise PrepError(f"selected task lacks two training pairs: {task_id}")
        held_out_index = 0
        support_indices = [index for index in range(len(train)) if index != held_out_index]
        fixtures.append(
            {
                "task_id": task_id,
                "held_out_train_pair_index": held_out_index,
                "support_train_pair_indices": support_indices,
                "support_train_pairs": [train[index] for index in support_indices],
                "held_out_train_input": train[held_out_index]["input"],
                "held_out_train_output_host_only": train[held_out_index]["output"],
                "query_test_outputs_included": False,
                "fixture_role": "train_only_leave_one_out",
            }
        )
    return fixtures


def inspect_profile3(profile_root: Path, summary_path: Path, extract_path: Path) -> dict[str, Any]:
    summary = read_json(require_file(summary_path, "profile3 summary"), "profile3 summary")
    extract = require_file(extract_path, "profile3 extracted solver")
    text = extract.read_text(encoding="utf-8")
    required_markers = {
        "save_strategy_no": 'save_strategy="no"' in text,
        "resets_adapter_before_group": "set_peft_model_state_dict(model, clone_state_dict(default_weights)" in text,
        "deletes_trainer_after_training": "del trainer" in text,
        "profile3_bf16_load": "load_in_4bit=False" in text and "dtype=torch.bfloat16" in text,
        "profile3_alpha_128_mismatch": "lora_alpha=128" in text,
    }
    if not all(required_markers.values()):
        raise PrepError(f"profile3 source markers changed: {required_markers}")
    if summary.get("initial_adapter_path") not in ("", None):
        raise PrepError("profile3 unexpectedly used an initial adapter")
    adapter_dir = profile_root / "adapter"
    return {
        "summary": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "extract_solver": str(extract_path),
        "extract_solver_sha256": sha256_file(extract),
        "initial_adapter_path": summary.get("initial_adapter_path", ""),
        "adapter_directory_present": adapter_dir.exists(),
        "evidence": required_markers,
        "conclusion": "no post_ttt_adapter_export_in_profile3",
    }


def proposal_binding(adapter_dir: Path, result_path: Path) -> dict[str, Any]:
    config_path = require_file(adapter_dir / "adapter_config.json", "proposal adapter config")
    weights_path = require_file(adapter_dir / "adapter_model.safetensors", "proposal adapter weights")
    config = read_json(config_path, "proposal adapter config")
    if int(config.get("r", 0)) != 8 or float(config.get("lora_alpha", 0)) != 16.0:
        raise PrepError("unexpected proposal adapter rank/alpha")
    if set(config.get("target_modules") or []) != set(TARGET_MODULES):
        raise PrepError("proposal adapter does not cover all seven projections")
    if "use_rslora" in config:
        raise PrepError("proposal adapter metadata unexpectedly changed; expected default non-RS behavior")
    result = read_json(require_file(result_path, "proposal canary result"), "proposal canary result")
    return {
        "path": str(adapter_dir),
        "config_sha256": sha256_file(config_path),
        "weights_sha256": sha256_file(weights_path),
        "config": config,
        "canary_result": str(result_path),
        "canary_result_sha256": sha256_file(result_path),
        "role": "proposal_noise_only",
        "not_teacher": True,
    }


def prepare(args: argparse.Namespace) -> Path:
    output = args.output.expanduser().resolve()
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise PrepError(f"refusing to reuse non-empty output: {output}")
    else:
        output.mkdir(parents=True)

    challenges_path = require_file(args.challenges, "train-only challenge panel")
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    if not isinstance(challenges, dict):
        raise PrepError("challenge panel is not a JSON object")
    fixtures = build_train_only_fixtures(challenges)

    ar_plan_path = require_file(args.ar_plan, "prior AR model receipt")
    ar_plan = read_json(ar_plan_path, "prior AR model receipt")
    model = require_dir(args.model, "BF16 Qwen3-4B checkpoint")
    uno_source = require_dir(args.uno_source, "teacher-enabled Uno source fork")
    uno_manifest = require_file(args.uno_manifest, "Uno source manifest")
    nvarc_source = require_file(args.nvarc_source, "canonical NVARC solver source")
    # Check the resolved targets, but retain the configured venv launcher in
    # the receipt.  Replacing a venv path with its uv-managed symlink target
    # would lose the environment contract needed by the later launcher.
    require_file(args.nvarc_runtime, "NVARC runtime Python")
    require_file(args.uno_runtime, "Uno runtime Python")
    nvarc_runtime_launcher = str(args.nvarc_runtime.expanduser())
    uno_runtime_launcher = str(args.uno_runtime.expanduser())

    uno_manifest_payload = read_json(uno_manifest, "Uno source manifest")
    source_schema = uno_manifest_payload.get("schema") or uno_manifest_payload.get("schema_version")
    if not source_schema:
        raise PrepError("Uno source manifest has no schema")
    nvarc_text = nvarc_source.read_text(encoding="utf-8")
    nvarc_markers = {
        "rank64": 'lora_r = env_int("NVARC_LORA_R", 64)' in nvarc_text,
        "alpha64": 'lora_alpha = env_int("NVARC_LORA_ALPHA", 64)' in nvarc_text,
        "rs_lora": "use_rslora=True" in nvarc_text,
        "all_seven_targets": all(f'"{target}"' in nvarc_text for target in TARGET_MODULES),
    }
    if not all(nvarc_markers.values()):
        raise PrepError(f"canonical NVARC LoRA contract changed: {nvarc_markers}")

    plan = {
        "schema": "nvarc-uno-full4b-teacher-gate-plan-v1",
        "status": "prepared_teacher_export_required",
        "created_by": str(Path(__file__).resolve()),
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "scope": "Full Qwen3-4B teacher equality on train-only ARC fixtures; no score or throughput claim",
        "base_model": model_binding(model, ar_plan),
        "data": {
            "path": str(challenges_path),
            "sha256": sha256_file(challenges_path),
            "selected_task_ids": list(TASKS),
            "query_test_outputs_read": False,
            "train_outputs_used_for_ttt_only": True,
            "fixtures_path": str(output / "TRAIN_ONLY_FIXTURES.json"),
        },
        "nvarc_teacher_contract": {
            "role": "teacher_all_rows",
            "rank": 64,
            "lora_alpha": 64,
            "use_rslora": True,
            "scaling": 8.0,
            "target_modules": list(TARGET_MODULES),
            "embed_tokens_or_lm_head": False,
            "source": str(nvarc_source),
            "source_sha256": sha256_file(nvarc_source),
            "source_markers": nvarc_markers,
            "export_required": True,
            "export_format": {
                "files": ["adapter_config.json", "adapter_model.safetensors"],
                "keys": "model.layers.<layer>.<target>.lora_A.weight and lora_B.weight",
                "tensor_count": 36 * len(TARGET_MODULES) * 2,
                "config_must_include_use_rslora_true": True,
            },
        },
        "proposal_adapter": proposal_binding(args.proposal, args.proposal_result),
        "profile3_evidence": inspect_profile3(args.profile3_root, args.profile3_summary, args.profile3_extract),
        "runtime": {
            "nvarc_python": nvarc_runtime_launcher,
            "nvarc_packages_expected": {
                "torch": "2.8.0+cu128",
                "transformers": "4.55.4",
                "peft": "0.17.1",
                "unsloth": "2025.9.7",
            },
            "nvarc_export_mode": {
                "load_in_4bit": False,
                "base_dtype": "bfloat16",
                "attn_implementation": "sdpa",
                "local_files_only": True,
                "why": "matches the BF16 HF reference used for teacher equality; this is not the deployed default 4-bit NVARC mode",
            },
            "uno_python": uno_runtime_launcher,
            "uno_source_root": str(uno_source),
            "uno_source_manifest": str(uno_manifest),
            "uno_source_manifest_sha256": sha256_file(uno_manifest),
            "uno_mode": {
                "base_checkpoint": "same local BF16 checkpoint",
                "teacher_adapter": "resident all-row role before warmup/graph capture",
                "proposal_adapter": "existing noise-row role; first teacher-only pass disables proposal",
                "local_files_only": True,
            },
            "quantization_discrepancy": {
                "canonical_nvarc_default_load_in_4bit": True,
                "gate_export_load_in_4bit": False,
                "profile3_extracted_solver_load_in_4bit": False,
                "decision": "this gate proves BF16 HF-to-Uno transfer only; a 4-bit production claim requires a separate matched quantized teacher gate",
            },
        },
        "gate_matrix": [
            "HF base versus Uno base on every fixture prompt",
            "HF BF16 base plus additive rank64 RS-LoRA teacher versus Uno teacher-only (proposal disabled)",
            "AR greedy sequence from the adapted HF teacher versus Uno teacher-only sequence",
            "repeat with proposal adapter enabled only on diffusion noise rows",
            "retain per-layer/per-target adapter load counts, max logit error, top-1 IDs, EOS/cap, and graph-hit telemetry",
        ],
        "acceptance": {
            "teacher_adapter_file_contract": "all 36 layers x 7 projections x A/B = 504 tensors; rank64; config use_rslora=true",
            "hf_teacher_logit_tolerance": 5e-2,
            "hf_teacher_top1_must_match": True,
            "uno_teacher_only_must_match_hf_teacher": True,
            "proposal_clean_rows_must_match_teacher_only": True,
            "proposal_noise_rows_must_change_above_numeric_floor": True,
            "no_arc_score_or_speed_claim": True,
        },
        "blockers": [
            "No authentic post-TTT adapter was saved by the profile3 run; root must run the bounded export first.",
            "The profile3 extracted solver used alpha=128 despite the canonical NVARC contract alpha=64; it is not a valid teacher export source.",
            "The current canary adapter is rank8/alpha16 proposal-only and must not be treated as the teacher.",
            "The gate uses BF16 HF parity; it does not establish deployed NVARC 4-bit parity.",
        ],
    }
    atomic_json(output / "TRAIN_ONLY_FIXTURES.json", fixtures)
    atomic_json(output / "PLAN.json", plan)
    return output


def validate_plan(path: Path) -> None:
    plan_path = require_file(path / "PLAN.json", "prepared plan")
    fixtures_path = require_file(path / "TRAIN_ONLY_FIXTURES.json", "train-only fixtures")
    plan = read_json(plan_path, "prepared plan")
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    if plan.get("schema") != "nvarc-uno-full4b-teacher-gate-plan-v1":
        raise PrepError("unexpected plan schema")
    if plan.get("status") != "prepared_teacher_export_required":
        raise PrepError("plan is not waiting for teacher export")
    if plan.get("gpu_launch_allowed") is not False:
        raise PrepError("preparer plan unexpectedly permits GPU launch")
    if [item.get("task_id") for item in fixtures] != list(TASKS):
        raise PrepError("fixture task IDs changed")
    if plan["nvarc_teacher_contract"]["scaling"] != 8.0:
        raise PrepError("teacher RS-LoRA scaling is not 8")
    print(json.dumps({"status": "valid", "plan": str(plan_path), "fixture_count": len(fixtures)}, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--ar-plan", type=Path, default=DEFAULT_AR_PLAN)
    parser.add_argument("--uno-source", type=Path, default=DEFAULT_UNO_SOURCE)
    parser.add_argument("--uno-manifest", type=Path, default=DEFAULT_UNO_MANIFEST)
    parser.add_argument("--proposal", type=Path, default=DEFAULT_PROPOSAL)
    parser.add_argument("--proposal-result", type=Path, default=DEFAULT_PROPOSAL_RESULT)
    parser.add_argument("--profile3-root", type=Path, default=DEFAULT_PROFILE3_ROOT)
    parser.add_argument("--profile3-summary", type=Path, default=DEFAULT_PROFILE3_SUMMARY)
    parser.add_argument("--profile3-extract", type=Path, default=DEFAULT_PROFILE3_EXTRACT)
    parser.add_argument("--nvarc-source", type=Path, default=DEFAULT_NVARC_SOURCE)
    parser.add_argument("--nvarc-runtime", type=Path, default=DEFAULT_NVARC_RUNTIME)
    parser.add_argument("--uno-runtime", type=Path, default=DEFAULT_UNO_RUNTIME)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.validate_only:
            validate_plan(args.output.expanduser().resolve())
        else:
            output = prepare(args)
            print(json.dumps({"status": "prepared", "output": str(output)}, sort_keys=True))
    except PrepError as exc:
        print(f"prepare failed: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
