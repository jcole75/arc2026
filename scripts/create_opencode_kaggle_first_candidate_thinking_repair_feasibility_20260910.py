#!/usr/bin/env python3
"""Stage a private, public-only four-L4 feasibility notebook.

This generator reuses the known Kaggle v5 runtime/bootstrap and PRoot bridge,
but embeds the exact frozen first-candidate -> thinking-repair solver bundle.
It deliberately does not push or execute a Kaggle kernel.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_PATH = ROOT / "scripts/create_opencode_kaggle_l4_solver3_diagnostic_20260909.py"
SUBMISSION_PATH = ROOT / "scripts/create_opencode_kaggle_l4_solver3_submission_20260909.py"
FROZEN_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910_prepared/"
    "bundle"
)
PROOT_PROBE_SOURCE = ROOT / "scripts/probe_opencode_proot_native_tools.py"
OUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-20260910.ipynb"
RECEIPT_DIR = ROOT / "eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910"
RECEIPT = RECEIPT_DIR / "STAGING_RECEIPT.json"

MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
MODEL_CONFIG_SHA256 = "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"
WHEEL_MANIFEST_SHA256 = "3e3320dc0c3d3711e25662f95cf9cb7310297577af4eaab7bee373471aabde6b"
RUN_ID = "opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910"
PRIVATE_KERNEL_SLUG = "jcole75/opencode-first-candidate-l4-feasibility"
SEED = 20260910
PUBLIC_IDS = [
    "8e5c0c38", "6e4f6532", "aa4ec2a5", "16b78196", "7b3084d4",
    "dd6b8c4b", "2d0172a1", "58490d8a", "981571dc", "8f3a5a89",
    "4c7dc4dd", "faa9f03d", "88bcf3b4", "db695cfb", "a32d8b75",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compressed_b64(raw: bytes) -> str:
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def read_label_free_panel(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    panel = json.loads(raw)
    if not isinstance(panel, dict) or list(panel) != PUBLIC_IDS:
        raise ValueError("frozen public random15 panel IDs drifted")
    for task_id, task in panel.items():
        if not isinstance(task, dict):
            raise ValueError(f"malformed task {task_id}")
        if not isinstance(task.get("train"), list) or not isinstance(task.get("test"), list):
            raise ValueError(f"malformed task pairs {task_id}")
        for pair in task["train"]:
            if set(pair) != {"input", "output"}:
                raise ValueError(f"malformed training pair {task_id}")
        for pair in task["test"]:
            if set(pair) != {"input"}:
                raise ValueError(f"query label or extra test field in {task_id}: {pair.keys()}")
    return raw, panel


def validate_frozen_bundle() -> tuple[bytes, dict, dict]:
    if not FROZEN_BUNDLE.is_dir():
        raise SystemExit(f"frozen first-candidate bundle is missing: {FROZEN_BUNDLE}")
    sums = FROZEN_BUNDLE / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"frozen bundle manifest is missing: {sums}")
    checked = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(sums)],
        cwd=FROZEN_BUNDLE, check=False, capture_output=True, text=True,
    )
    if checked.returncode != 0:
        raise SystemExit("frozen bundle SHA256SUMS validation failed: " + checked.stderr[-2000:])
    plan = json.loads((FROZEN_BUNDLE / "PLAN.json").read_text())
    commands = json.loads((FROZEN_BUNDLE / "COMMANDS.json").read_text())
    argv = commands.get("actual_argv") or commands.get("argv")
    if not isinstance(argv, list):
        raise ValueError("frozen COMMANDS.json has no argv")
    required = {
        "--context-size": "262144",
        "--output-limit": "32768",
        "--concurrency": "15",
        "--max-unmodified-solver-steps": "6",
        "--no-write-rescue-timeout": "inf",
        "--no-write-rescue-variant": "xhigh",
        "--no-write-rescue-max-steps": "0",
        "--rlm-compaction-policy": "qwen27_nonthinking_matched",
    }
    for flag, value in required.items():
        if flag not in argv or argv[argv.index(flag) + 1] != value:
            raise ValueError(f"frozen argv lost required {flag}={value}")
    for flag in (
        "--single-code-only", "--airv-mode", "--prompt-only-test-inputs",
        "--autonomous-artifact-contract", "--detailed-training-feedback",
        "--disable-runtime-recovery", "--disable-direct-candidates",
        "--rlm-training-context", "--no-task-timeout", "--stop-on-training-pass",
        "--solver-tool-first", "--no-write-rescue-disable-thinking",
    ):
        if flag not in argv:
            raise ValueError(f"frozen argv lost required flag {flag}")
    panel_raw = (FROZEN_BUNDLE / "challenges.json").read_bytes()
    _, panel = read_label_free_panel(FROZEN_BUNDLE / "challenges.json")
    base = load_module(DIAGNOSTIC_PATH, "_kaggle_l4_diag_for_first_candidate")
    base.BUNDLE_ROOT = FROZEN_BUNDLE
    bundle_archive = base.bundle_archive()
    return bundle_archive, plan, commands


def runner_command_source() -> str:
    return r'''
def runner_command(panel, baseline, output_dir, ids, concurrency, budget):
    bundle = Path(STATE["bundle"]["path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable, "-u", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
        "--single-code-only", "--airv-mode", "single", "--prompt-only-test-inputs",
        "--board-encoding", "digits", "--context-size", "262144",
        "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--autonomous-artifact-contract", "--detailed-training-feedback",
        "--concurrency", str(concurrency), "--deadline-seconds", "0",
        "--final-buffer-seconds", "0", "--challenges", str(panel),
        "--nvarc-submission", str(baseline),
        "--output", str(output_dir / "submission.json"),
        "--records-output", str(output_dir / "records.json"),
        "--scratch-root", str(output_dir / "scratch"),
        "--base-url", f"http://127.0.0.1:{SERVER_PORT}",
        "--model-id", MODEL_ID,
        "--opencode-bin", STATE["runtime"]["binaries"]["opencode"],
        "--bwrap-bin", STATE["runtime"]["binaries"]["bwrap"],
        "--opencode-sandbox", "--sandbox-network-mode", "proot",
        "--proot-rlm-bridge", "--proot-bin", STATE["runtime"]["binaries"]["proot"],
        "--sandbox-python-bin", sys.executable, "--proot-allow-bash",
        "--rlm-training-context", "--disable-runtime-recovery",
        "--disable-direct-candidates", "--no-task-timeout",
        "--stop-on-training-pass", "--solver-tool-first",
        "--max-unmodified-solver-steps", "6",
        "--no-write-rescue-timeout", "inf",
        "--no-write-rescue-variant", "xhigh",
        "--no-write-rescue-max-steps", "0",
        "--no-write-rescue-disable-thinking",
        "--rlm-compaction-policy", "qwen27_nonthinking_matched",
    ]
'''


def validate_runner_contract(commands: dict) -> dict:
    """Compare exported command behavior to frozen COMMANDS after path mapping."""
    frozen = commands.get("actual_argv") or commands.get("argv")
    if not isinstance(frozen, list):
        raise ValueError("frozen command argv is not a list")

    def option_map(argv: list[str]) -> dict[str, object]:
        result: dict[str, object] = {}
        i = 0
        while i < len(argv):
            item = argv[i]
            if not isinstance(item, str) or not item.startswith("--"):
                i += 1
                continue
            if i + 1 < len(argv) and isinstance(argv[i + 1], str) and not argv[i + 1].startswith("--"):
                result[item] = argv[i + 1]
                i += 2
            else:
                result[item] = True
                i += 1
        return result

    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_argv_") as tmp:
        namespace = {
            "Path": Path,
            "STATE": {
                "bundle": {"path": "/normalized/bundle"},
                "runtime": {"binaries": {
                    "opencode": "/normalized/opencode",
                    "bwrap": "/normalized/bwrap",
                    "proot": "/normalized/proot",
                }},
            },
            "SERVER_PORT": 8042,
            "MODEL_ID": "qwen38-l4-tp4-context262144-v2",
            "sys": SimpleNamespace(executable="/normalized/python"),
        }
        exec(runner_command_source(), namespace)
        exported = namespace["runner_command"](
            Path("/normalized/panel.json"), Path("/normalized/empty_baseline.json"),
            Path(tmp) / "public_random15", PUBLIC_IDS, 15, 1200,
        )
    frozen_map = option_map(frozen)
    exported_map = option_map(exported)
    path_or_endpoint_flags = {
        "--challenges", "--nvarc-submission", "--output", "--records-output",
        "--scratch-root", "--base-url", "--model-id", "--opencode-bin",
        "--bwrap-bin", "--proot-bin", "--sandbox-python-bin",
        "--sandbox-network-mode",
    }
    preserved = {}
    for flag, value in frozen_map.items():
        if flag in path_or_endpoint_flags:
            continue
        if exported_map.get(flag) != value:
            raise ValueError(
                f"frozen solver argv drifted for {flag}: {value!r} -> {exported_map.get(flag)!r}"
            )
        preserved[flag] = value
    expected_adaptations = {
        "--sandbox-network-mode": "proot",
        "--proot-rlm-bridge": True,
        "--proot-allow-bash": True,
    }
    for flag, value in expected_adaptations.items():
        if exported_map.get(flag) != value:
            raise ValueError(f"expected Kaggle PRoot adaptation missing: {flag}={value!r}")
    return {
        "frozen_behavior_flags_preserved": True,
        "preserved_flag_count": len(preserved),
        "path_runtime_flags_normalized": sorted(path_or_endpoint_flags),
        "expected_adaptations": expected_adaptations,
        "exported_base_url": exported_map["--base-url"],
        "exported_model_id": exported_map["--model-id"],
        "exported_concurrency": exported_map["--concurrency"],
    }


def fixed_main_source() -> str:
    return r'''
def _fixed_public_context(challenge_path, challenges):
    global PUBLIC_SCORE_CONTEXT
    score_dir = WORK / "score_observations"
    score_dir.mkdir(parents=True, exist_ok=True)
    panel_raw = json.dumps(challenges, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False).encode() + b"\n"
    panel_copy = _immutable_write_bytes(
        score_dir / "public_evaluation_challenges.json", panel_raw,
    )
    solution_path = Path(
        "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/"
        "arc-agi_evaluation_solutions.json"
    )
    if not solution_path.is_file():
        STATE["public_scorer"] = {
            "available": False, "mode": "visible_evaluation",
            "reason": "matching public solution attachment is absent",
            "workspace": str(score_dir),
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": False,
            "solver_query_labels_available": False,
        }
        PUBLIC_SCORE_CONTEXT = None
        return
    PUBLIC_SCORE_CONTEXT = {
        "mode": "visible_evaluation",
        "panel_path": str(panel_copy),
        "solutions_path": str(solution_path),
        "panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "solutions_sha256": None,
        "directory": str(score_dir),
    }
    STATE["public_scorer"] = {
        "available": True, "mode": "visible_evaluation",
        "workspace": str(score_dir),
        "workspace_scope": "outside all PRoot solver scratch directories",
        "panel_sha256": PUBLIC_SCORE_CONTEXT["panel_sha256"],
        "solutions_path_scope": "read only by isolated scorer child",
        "solutions_sha256": None,
        "generation_query_labels_read": False,
        "public_scorer_query_labels_read": False,
        "solver_query_labels_available": False,
        "score_curve": str(score_dir / "score_curve.json"),
    }


def _write_embedded_proot_probe():
    helper_raw = gzip.decompress(
        base64.b64decode(META["proot_probe_source_b64"])
    )
    helper = WORK / "probe_opencode_proot_native_tools.py"
    helper.write_bytes(helper_raw)
    observed = digest(helper)
    if observed != META["proot_probe_source_sha256"]:
        raise RuntimeError("embedded PRoot probe helper hash mismatch")
    sys.path.insert(0, str(WORK))
    STATE["proot_probe_helper"] = {
        "path": str(helper), "sha256": observed, "source_scope": "model-free runtime probe",
    }
    write_json("PROOT_PROBE_HELPER.json", STATE["proot_probe_helper"])


def main():
    global PUBLIC_SCORE_CONTEXT
    try:
        rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
        if rerun in {"1", "true", "yes", "on"}:
            raise RuntimeError("public feasibility artifact refuses hidden competition reruns")
        if rerun not in {"", "0", "false", "no", "off"}:
            raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value")
        public_raw = gzip.decompress(base64.b64decode(CONSTANTS["PUBLIC_B64"]))
        public_path = WORK / "arc-agi_evaluation_challenges.json"
        public_path.write_bytes(public_raw)
        challenges = _load_challenges(public_path)
        ids = list(META["public_task_ids"])
        if list(challenges) != ids or len(ids) != 15:
            raise RuntimeError("embedded public random15 panel does not match frozen IDs")
        ordered_path = WORK / "ordered_challenges.json"
        ordered_path.write_text(
            json.dumps({task_id: challenges[task_id] for task_id in ids}, sort_keys=False) + "\n"
        )
        STATE["competition"] = {
            "mode": "visible_evaluation",
            "path": str(public_path),
            "sha256": digest(public_path),
            "task_count": len(challenges),
            "selected_task_ids": ids,
            "selection": "frozen public random15 panel; seed 20260910",
            "task_order_seed": 20260910,
            "ordered_challenges_sha256": digest(ordered_path),
            "query_labels_read": False,
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": False,
        }
        STATE["training_task_ids"] = []
        STATE["public_task_ids"] = ids
        _fixed_public_context(public_path, challenges)
        _atomic_submission(_empty_submission(challenges), challenges)
        write_json("COMPETITION_INPUT.json", STATE["competition"])
        enforce_four_l4()
        bundle = unpack_embedded_bundle()
        baseline = bundle / "empty_baseline.json"
        if not baseline.is_file():
            raise FileNotFoundError("frozen bundle empty_baseline.json is missing")
        if digest(baseline) != META["empty_baseline_sha256"]:
            raise RuntimeError("frozen empty_baseline.json hash mismatch")
        prepare_runtime()
        _write_embedded_proot_probe()
        proot_cpu_probe(bundle)
        model_root, site, runtime = prepare_assets()
        phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE
        start_server(model_root, site, runtime, phase_deadline)
        model_admission_request()
        budget = max(1, int(phase_deadline - now()))
        phase, phase_dir = run_runner(
            "public_random15", ordered_path, baseline, ids, 15, budget, challenges,
        )
        STATE["phases"]["public_random15"]["prediction_bank"] = {
            "submission": str(phase_dir / "submission.json"),
            "records": str(phase_dir / "records.json"),
            "raw_runner_log": str(phase_dir / "runner.log"),
            "partial_predictions_preserved": True,
        }
        if phase.get("outcome_class") == "budget_censored":
            STATE["status"] = "public_phase_budget_censored"
        elif phase.get("returncode") == 0:
            STATE["status"] = "public_predictions_banked"
        else:
            STATE["status"] = "public_phase_failed"
    except BaseException as exc:
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_KAGGLE_FIRST_CANDIDATE_FEASIBILITY_COMPLETE=true")
'''


def build_source(base, dynamic_module, bundle_raw: bytes, panel_raw: bytes, metadata: dict) -> str:
    empty_training = b"{}\n"
    source = base.source_cell(
        compressed_b64(empty_training), compressed_b64(panel_raw),
        compressed_b64(bundle_raw), metadata,
    )
    old_clock = "MAX_SECONDS = 6000.0\nTRAIN_SECONDS = 1800.0\nARCHIVE_RESERVE = 180.0"
    new_clock = (
        '_RERUN_ENV = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()\n'
        'if _RERUN_ENV not in {"", "0", "false", "no", "off"}:\n'
        '    if _RERUN_ENV in {"1", "true", "yes", "on"}:\n'
        '        raise RuntimeError("public feasibility artifact refuses hidden reruns")\n'
        '    raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value")\n'
        'HIDDEN_RERUN = False\n'
        'MAX_SECONDS = float(META["visible_max_seconds"])\n'
        'TRAIN_SECONDS = 0.0\n'
        'ARCHIVE_RESERVE = float(META["archive_reserve_seconds"])'
    )
    if old_clock not in source:
        raise RuntimeError("diagnostic source clock marker changed")
    source = source.replace(old_clock, new_clock, 1)
    # Keep the inherited diagnostic helpers available for provenance, but make
    # the active fixed-panel path unambiguous.  The dynamic runtime below owns
    # the only names used by its run loop.
    source = source.replace("\ndef runner_command(", "\ndef legacy_runner_command(", 1)
    source = source.replace("\ndef run_runner(", "\ndef legacy_run_runner(", 1)
    main_start = source.index("def main():")
    dynamic = dynamic_module.DYNAMIC_RUNTIME.replace(
        "__PUBLIC_SCORE_WORKER_SOURCE__",
        repr((ROOT / "scripts/score_opencode_public_live.py").read_text(encoding="utf-8")),
    )
    dynamic_main_start = dynamic.index("def main():")
    dynamic_prefix = (
        runner_command_source() + "\n" + dynamic[:dynamic_main_start]
    )
    source = source[:main_start] + dynamic_prefix + fixed_main_source() + "\nmain()\n"
    source = source.replace(
        'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"',
        'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"',
    )
    if 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"' not in source:
        raise RuntimeError("sampling seed patch did not apply")
    return source


def notebook(source: str, metadata: dict) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Public-only Qwen3.8 NVFP4 first-candidate feasibility on four L4s\n",
                    "\n",
                    "This private diagnostic stages the frozen first-candidate -> thinking-repair solver for the fixed seed-20260910 random15 panel. Model startup, PRoot admission, and public generation share one 1,800-second clock; partial prediction checkpoints and records are preserved when the clock censors completion. The solver receives prompt-only test inputs and no query labels. Any public score is produced only by an isolated host-side child from immutable checkpoints. This notebook is a separate diagnostic artifact and does not modify or represent pending submission 56135363.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "arc2026_standalone": metadata,
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [
                    {"source": MODEL_DATASET, "datasetId": 0},
                    {"source": WHEEL_DATASET, "datasetId": 1},
                    {"source": RUNTIME_DATASET, "datasetId": 2},
                ],
                "dockerImagePinnings": [
                    "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
                ],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "kernelRunTimeout": 1800,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    args = parser.parse_args()

    panel_raw, panel = read_label_free_panel(FROZEN_BUNDLE / "challenges.json")
    bundle_raw, plan, commands = validate_frozen_bundle()
    argv_validation = validate_runner_contract(commands)
    helper_raw = PROOT_PROBE_SOURCE.read_bytes()
    helper_sha = sha256_bytes(helper_raw)
    base = load_module(DIAGNOSTIC_PATH, "_kaggle_l4_diag_first_candidate")
    dynamic = load_module(SUBMISSION_PATH, "_kaggle_l4_submission_runtime")

    metadata = {
        "run_id": RUN_ID,
        "private_kernel_slug": PRIVATE_KERNEL_SLUG,
        "artifact_scope": "private public-only Kaggle feasibility staging; not pushed",
        "export_invocation": (
            'PATH="$PWD/.venv/bin:$PATH" .venv/bin/python '
            'scripts/push_kaggle_kernel.py '
            '--source notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-20260910.ipynb '
            '--kernel-id jcole75/opencode-first-candidate-l4-feasibility '
            '--title "ARC 2026 - First-candidate thinking-repair L4 feasibility" '
            '--competition-source arc-prize-2026-arc-agi-2 '
            '--dataset-source jcole75/qwen38-27b-nvfp4-hf-snapshot '
            '--dataset-source jcole75/qwen38-vllm0271-cu130-packs-20260822bm '
            '--dataset-source jcole75/arc2026-qwen38-opencode-runtime '
            '--machine-shape NvidiaL4 --accelerator NvidiaL4 '
            '--no-default-datasets --no-default-models --offline --timeout 1800 '
            '--min-remaining-gpu-hours 2.1'
        ),
        "solver_arm": "frozen first-candidate -> thinking repair",
        "sampling_seed": SEED,
        "panel": "fixed public random15",
        "public_task_ids": PUBLIC_IDS,
        "training_task_ids": [],
        "public_panel_sha256": sha256_bytes(panel_raw),
        "training_panel_sha256": sha256_bytes(b"{}\n"),
        "bundle_archive_sha256": sha256_bytes(bundle_raw),
        "bundle_plan_sha256": sha256_file(FROZEN_BUNDLE / "PLAN.json"),
        "bundle_commands_sha256": sha256_file(FROZEN_BUNDLE / "COMMANDS.json"),
        "bundle_manifest_sha256": sha256_file(FROZEN_BUNDLE / "SHA256SUMS"),
        "bundle_source_runner_sha256": commands.get("source_runner_sha256"),
        "bundle_run_id": plan.get("run_id"),
        "empty_baseline_sha256": sha256_file(FROZEN_BUNDLE / "empty_baseline.json"),
        "argv_validation": argv_validation,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "embedded_payload_contains_query_labels": False,
        "solver_query_labels_available": False,
        "public_scoring": "host-only isolated child; labels never enter solver",
        "partial_prediction_policy": "immutable hash-bound checkpoints and full-shape atomic submission",
        "visible_max_seconds": 1800.0,
        "provider_timeout_seconds": 1800,
        "kernel_run_timeout_seconds": 1800,
        "archive_reserve_seconds": 180.0,
        "startup_inclusive": True,
        "outer_clock_scope": "model startup, PRoot admission, solver, checkpointing, cleanup",
        "frozen_source_budget_seconds": plan.get("external_budget_seconds"),
        "matched_frozen_cutoff_enforced": False,
        "feasibility_runtime_note": "outer public cap is 1800 seconds; frozen runner deadline remains disabled",
        "context_size": 262144,
        "output_limit": 32768,
        "concurrency": 15,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "rlm_compaction_policy": "qwen27_nonthinking_matched",
        "sandbox_protocol": "hardened-proot-offline-loopback-rlm-bridge-v1",
        "proot_probe_source_sha256": helper_sha,
        "proot_probe_source_b64": compressed_b64(helper_raw),
        "model_dataset": MODEL_DATASET,
        "wheel_dataset": WHEEL_DATASET,
        "runtime_dataset": RUNTIME_DATASET,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "wheel_manifest_sha256": WHEEL_MANIFEST_SHA256,
        "server_protocol": {
            "model_id": "qwen38-l4-tp4-context262144-v2",
            "port": 8042,
            "tensor_parallel_size": 4,
            "server_max_model_len": 262144,
            "max_num_seqs": 15,
            "max_num_batched_tokens": 8192,
            "kv_cache_memory_bytes": 8589934592,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
        },
    }
    source = build_source(base, dynamic, bundle_raw, panel_raw, metadata)
    sentinel = "__QUERY_LABEL_SENTINEL_20260910__"
    if sentinel in source or sentinel in json.dumps(panel):
        raise RuntimeError("source purity sentinel unexpectedly present")
    if "arc-agi_evaluation_solutions.json" not in source:
        raise RuntimeError("host-side public scoring path is missing")
    compile(source, str(args.output), "exec")
    notebook_payload = notebook(source, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook_payload, indent=1) + "\n")
    receipt = {
        "schema": "opencode-kaggle-feasibility-staging-v1",
        "run_id": RUN_ID,
        "artifact_scope": metadata["artifact_scope"],
        "private_kernel_slug": PRIVATE_KERNEL_SLUG,
        "notebook": str(args.output),
        "notebook_sha256": sha256_file(args.output),
        "notebook_bytes": args.output.stat().st_size,
        "bundle_root": str(FROZEN_BUNDLE),
        "bundle_archive_sha256": metadata["bundle_archive_sha256"],
        "bundle_plan_sha256": metadata["bundle_plan_sha256"],
        "bundle_commands_sha256": metadata["bundle_commands_sha256"],
        "bundle_manifest_sha256": metadata["bundle_manifest_sha256"],
        "empty_baseline_sha256": metadata["empty_baseline_sha256"],
        "public_panel_sha256": metadata["public_panel_sha256"],
        "proot_probe_source_sha256": helper_sha,
        "public_task_ids": PUBLIC_IDS,
        "accelerator": "nvidiaL4",
        "gpu_count": 4,
        "max_seconds": 1800.0,
        "provider_timeout_seconds": 1800,
        "kernel_run_timeout_seconds": 1800,
        "startup_inclusive": True,
        "archive_reserve_seconds": 180.0,
        "pending_submission_reference": 56135363,
        "pending_submission_modified": False,
        "kaggle_push_performed": False,
        "kaggle_execution_performed": False,
        "vast_execution_performed": False,
        "export_invocation": metadata["export_invocation"],
        "argv_validation": argv_validation,
        "source_purity": {
            "query_labels_deployed": False,
            "query_outputs_available": False,
            "distinctive_sentinel_absent": True,
            "host_scoring_isolated": True,
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
