#!/usr/bin/env python3
"""Prepare, but do not dispatch, a receipt-capable rescue base bundle."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1"
TARGET_ID = "opencode_rlm27_first_candidate_receipt_instrumented_base_20260915"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_first_candidate_receipt_base_preparation_20260915.json"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"{label}: expected one replacement target, got {source.count(old)}")
    return source.replace(old, new, 1)


def patch_evaluator(path: Path) -> None:
    source = path.read_text()
    source = replace_once(
        source,
        "from src.modules import opencode_arc_efficiency as efficiency\n",
        "from src.modules import opencode_arc_efficiency as efficiency\n"
        "import opencode_first_candidate_verifier_receipt as candidate_receipt\n",
        "receipt import",
    )
    source = replace_once(
        source,
        "    atomic_best_rank: tuple[int, float, float, int] = (0, 0.0, 0.0, 0)\n",
        "    atomic_best_rank: tuple[int, float, float, int] = (0, 0.0, 0.0, 0)\n"
        "    first_candidate_training_receipt: dict[str, Any] | None = None\n",
        "receipt state",
    )
    source = replace_once(
        source,
        "        nonlocal verified_solver_escrow\n",
        "        nonlocal verified_solver_escrow, first_candidate_training_receipt\n",
        "receipt nonlocal",
    )
    source = replace_once(
        source,
        "            source_sha256 = hashlib.sha256(solver_source).hexdigest()\n"
        "            journal_row = {\n",
        "            source_sha256 = hashlib.sha256(solver_source).hexdigest()\n"
        "            if stop_after_first_nonstub:\n"
        "                receipt_context = candidate_receipt.fixture_context_identity(\n"
        "                    {name: _protected_path(fixture_dir, name) for name in\n"
        "                     (\"arc_data.json\", \"tests.py\")},\n"
        "                    python_bin=python_bin,\n"
        "                    sandbox_mode=str(getattr(args, \"sandbox_network_mode\", \"isolated\")),\n"
        "                )\n"
        "                first_candidate_training_receipt = candidate_receipt.make_receipt(\n"
        "                    solver_source=solver_source, context_identity=receipt_context,\n"
        "                    returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,\n"
        "                    execution_status=\"completed\", timeout_seconds=15.0,\n"
        "                )\n"
        "            journal_row = {\n",
        "receipt capture",
    )
    source = replace_once(
        source,
        '                "training_passed": bool(verified_solver_escrow),\n'
        "            },\n",
        '                "training_passed": bool(verified_solver_escrow),\n'
        '                "verifier_receipt": first_candidate_training_receipt,\n'
        "            },\n",
        "receipt persistence",
    )
    control = (
        "Your candidate is saved in solver.py. The host training-only verifier did not pass. "
        "Run the unchanged tests.py, inspect the training feedback, and repair or replace the "
        "transformation. Continue until the general solver passes the training examples."
    )
    source = replace_once(
        source,
        "            solver_done_path.unlink(missing_ok=True)\n"
        "            repair_config_sha = _file_sha256_if_exists(scratch_dir / 'opencode.json')\n"
        "            thinking_repair = run_stage(\n"
        "                scratch_dir, name='first_candidate_thinking_repair',\n"
        f"                prompt={control!r},\n",
        "            solver_done_path.unlink(missing_ok=True)\n"
        "            repair_config_sha = _file_sha256_if_exists(scratch_dir / 'opencode.json')\n"
        "            repair_source = (scratch_dir / 'solver.py').read_bytes()\n"
        "            repair_context = candidate_receipt.fixture_context_identity(\n"
        "                {name: _protected_path(scratch_dir, name) for name in\n"
        "                 ('arc_data.json', 'tests.py')},\n"
        "                python_bin=_solver_python_bin(\n"
        "                    sandbox=bool(args.opencode_sandbox),\n"
        "                    sandbox_network_mode=getattr(args, 'sandbox_network_mode', 'isolated'),\n"
        "                    sandbox_python_bin=getattr(args, 'sandbox_python_bin', None),\n"
        "                ),\n"
        "                sandbox_mode=str(getattr(args, 'sandbox_network_mode', 'isolated')),\n"
        "            )\n"
        "            repair_prompt, receipt_delivery = candidate_receipt.render_repair_prompt(\n"
        "                enabled=bool(getattr(args, 'first_candidate_verifier_receipt', False)),\n"
        "                receipt=first_candidate.get('verifier_receipt'),\n"
        "                solver_source=repair_source, context_identity=repair_context,\n"
        "            )\n"
        "            thinking_repair = run_stage(\n"
        "                scratch_dir, name='first_candidate_thinking_repair',\n"
        "                prompt=repair_prompt,\n",
        "repair handoff",
    )
    source = replace_once(
        source,
        "            thinking_repair['candidate_source_sha256'] = first_candidate['source_sha256']\n"
        "            stages.append(thinking_repair)\n",
        "            thinking_repair['candidate_source_sha256'] = first_candidate['source_sha256']\n"
        "            thinking_repair['verifier_receipt_delivery'] = receipt_delivery\n"
        "            stages.append(thinking_repair)\n",
        "delivery bookkeeping",
    )
    source = replace_once(
        source,
        '    parser.add_argument(\n'
        '        "--no-write-rescue-disable-thinking",\n'
        '        action="store_true",\n'
        '        help="Opt in to native chat_template_kwargs.enable_thinking=false only during the same-session no-write rescue.",\n'
        '    )\n',
        '    parser.add_argument(\n'
        '        "--no-write-rescue-disable-thinking",\n'
        '        action="store_true",\n'
        '        help="Opt in to native chat_template_kwargs.enable_thinking=false only during the same-session no-write rescue.",\n'
        '    )\n'
        '    parser.add_argument("--first-candidate-verifier-receipt", action="store_true")\n',
        "evaluator receipt flag",
    )
    if source.count('--first-candidate-verifier-receipt') != 1:
        raise RuntimeError("evaluator receipt flag was not added exactly once")
    source = replace_once(
        source,
        '            "no_write_rescue_timeout": no_write_rescue_timeout,\n',
        '            "no_write_rescue_timeout": no_write_rescue_timeout,\n'
        '            "first_candidate_verifier_receipt": bool(\n'
        '                getattr(args, "first_candidate_verifier_receipt", False)\n'
        '            ),\n',
        "settings identity",
    )
    path.write_text(source)


def patch_fallback(path: Path) -> None:
    source = path.read_text()
    source = replace_once(
        source,
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n',
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n'
        '    parser.add_argument("--first-candidate-verifier-receipt", action="store_true")\n',
        "fallback flag",
    )
    path.write_text(source)


def patch_command_builder(path: Path) -> None:
    source = path.read_text()
    needle = (
        "            if plan.get('no_write_rescue_disable_thinking') is True:\n"
        "                run.append('--no-write-rescue-disable-thinking')\n"
    )
    replacement = needle + (
        "            if plan.get('first_candidate_verifier_receipt') is True:\n"
        "                run.append('--first-candidate-verifier-receipt')\n"
    )
    if source.count(needle) != 1:
        raise RuntimeError("matched command-builder branch changed")
    source = source.replace(needle, replacement, 1)
    needle = (
        "        if plan.get('no_write_rescue_disable_thinking') is True:\n"
        "            run.append('--no-write-rescue-disable-thinking')\n"
    )
    replacement = needle + (
        "        if plan.get('first_candidate_verifier_receipt') is True:\n"
        "            run.append('--first-candidate-verifier-receipt')\n"
    )
    if source.count(needle) != 1:
        raise RuntimeError("legacy command-builder branch changed")
    path.write_text(source.replace(needle, replacement, 1))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def mechanism_smoke(bundle: Path) -> dict:
    sys.path[:0] = [str(bundle), str(bundle / "scripts")]
    protocol = load(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py", "receipt_protocol")
    candidate = b"def transform(grid):\n    return grid\n"
    with tempfile.TemporaryDirectory() as raw:
        scratch = Path(raw) / "scratch"
        scratch.mkdir()
        for name, text in {
            "README.md": "training only\n",
            "arc_data.json": '{"train":[]}\n',
            "tests.py": "raise SystemExit(1)\n",
            "opencode.json": "{}\n",
            "solver.py": candidate.decode(),
        }.items():
            (scratch / name).write_text(text)
        fixture = protocol.create_host_fixture(scratch)
        fixture_dir = Path(fixture["host_fixture_dir"])
        context = protocol.candidate_receipt.fixture_context_identity(
            {name: fixture_dir / name for name in ("arc_data.json", "tests.py")},
            python_bin="/usr/bin/python3",
            sandbox_mode="isolated",
        )
        receipt = protocol.candidate_receipt.make_receipt(
            solver_source=candidate,
            context_identity=context,
            returncode=1,
            stdout="training pair 0 mismatch\n",
        )
        control, disabled = protocol.candidate_receipt.render_repair_prompt(
            enabled=False,
            receipt=receipt,
            solver_source=candidate,
            context_identity=context,
        )
        treatment, enabled = protocol.candidate_receipt.render_repair_prompt(
            enabled=True,
            receipt=receipt,
            solver_source=candidate,
            context_identity=context,
        )
        if control != protocol.candidate_receipt.CONTROL_REPAIR_PROMPT:
            raise RuntimeError("disabled receipt changed the control prompt")
        if not enabled.get("delivered") or "training pair 0 mismatch" not in treatment:
            raise RuntimeError("bound receipt was not delivered")
        stale, stale_decision = protocol.candidate_receipt.render_repair_prompt(
            enabled=True,
            receipt=receipt,
            solver_source=candidate + b"# mutation\n",
            context_identity=context,
        )
        if stale != control or stale_decision.get("reason") != "candidate_source_mismatch":
            raise RuntimeError("stale receipt did not fail closed to the control prompt")
    return {
        "disabled_prompt_byte_identical": True,
        "bound_diagnostic_delivered_once_by_helper": True,
        "stale_candidate_falls_back": True,
        "additional_verifier_invocations_in_source": 0,
        "receipt_diagnostic_budget_bytes": 4096,
        "query_inputs_or_scores_accepted_by_receipt_module": False,
    }


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    before_eval = (SOURCE / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    pending = TARGET.parent.with_name(TARGET.parent.name + f".pending-{os.getpid()}")
    shutil.copytree(SOURCE, pending / "bundle", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    bundle = pending / "bundle"
    shutil.copy2(ROOT / "scripts/opencode_first_candidate_verifier_receipt.py", bundle / "scripts")
    patch_evaluator(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    patch_fallback(bundle / "scripts/run_nvarc_opencode_fallback.py")
    patch_command_builder(bundle / "scripts/run_rlm_vision_pair.py")
    plan_path = bundle / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update({
        "run_id": TARGET_ID,
        "experiment": TARGET_ID,
        "source_run_id": SOURCE_ID,
        "dispatch_status": "instrumented_mechanism_base_not_dispatchable",
        "first_candidate_verifier_receipt": False,
        "purpose": "Locally gate a candidate-bound existing-verifier diagnostic handoff.",
        "query_labels_deployed": False,
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    after_eval = (bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    if before_eval.count("_run_solver_command(") != after_eval.count("_run_solver_command("):
        raise RuntimeError("receipt instrumentation changed verifier invocation sites")
    smoke = mechanism_smoke(bundle)
    for path in (
        bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py",
        bundle / "scripts/run_nvarc_opencode_fallback.py",
        bundle / "scripts/run_rlm_vision_pair.py",
        bundle / "scripts/opencode_first_candidate_verifier_receipt.py",
    ):
        subprocess.run([sys.executable, "-m", "py_compile", str(path)], check=True)
    manifest(bundle)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    TARGET.parent.parent.mkdir(parents=True, exist_ok=True)
    pending.rename(TARGET.parent)
    result = {
        "schema": "opencode-first-candidate-receipt-base-preparation-v1",
        "status": "prepared_local_mechanism_base_not_dispatched",
        "source_run_id": SOURCE_ID,
        "target_id": TARGET_ID,
        "bundle": str(TARGET),
        "bundle_manifest_sha256": hashlib.sha256((TARGET / "SHA256SUMS").read_bytes()).hexdigest(),
        "feature_default_enabled": False,
        "query_labels_deployed": False,
        "mechanism_smoke": smoke,
        "dispatch_gate": "Requires selected rescue-on reference and a frozen paired treatment/control design.",
    }
    RECEIPT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(RECEIPT)


if __name__ == "__main__":
    main()
