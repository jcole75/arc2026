#!/usr/bin/env python3
"""Freeze compact ARC guidance as a one-factor successor to the live multi-query run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE = Path("/lambda/nfs/east-3/arc2026-drm/runs")
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_preparation_20260915.json"


COMPACT_BLOCK = '''
COMPACT_ARC_SKILL_VERSION = "arc-compact-guidance-v1"
COMPACT_ARC_SKILL_REQUIREMENT = (
    "Compare training input/output shapes and changed regions, then describe one shared "
    "transformation using color roles and object relations rather than fixed coordinates. "
    "Check an alternative rule against every training pair. Save and training-test a "
    "provisional transform(grid) when you have a coherent hypothesis. If it passes, remove "
    "branches unsupported by the demonstrations and check visible test-input structure "
    "conceptually for an unobserved regime. Let the host execute test inputs."
)
COMPACT_ARC_SKILL_SHA256 = hashlib.sha256(COMPACT_ARC_SKILL_REQUIREMENT.encode("utf-8")).hexdigest()


def compact_arc_skill_identity(args: argparse.Namespace) -> dict[str, Any]:
    active = bool(getattr(args, "compact_arc_skill", False))
    return {
        "compact_arc_skill": active,
        "compact_arc_skill_version": COMPACT_ARC_SKILL_VERSION if active else None,
        "compact_arc_skill_sha256": COMPACT_ARC_SKILL_SHA256 if active else None,
    }


def add_compact_arc_skill(prompt: str, args: argparse.Namespace) -> str:
    if not bool(getattr(args, "compact_arc_skill", False)):
        return prompt
    return prompt.rstrip() + "\\n\\n" + COMPACT_ARC_SKILL_REQUIREMENT

'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label}: expected exactly one anchor, found {text.count(old)}")
    return text.replace(old, new, 1)


def patch_evaluator(path: Path) -> None:
    text = path.read_text()
    anchor = "ARC2_AGENT_SKILL_SHA256 = hashlib.sha256(STRUCTURED_SYNTHESIS_REQUIREMENT.encode(\"utf-8\")).hexdigest()\n\n"
    text = replace_once(text, anchor, anchor + COMPACT_BLOCK, "compact constants")
    anchor = '    if atomic_commit_tool:\n        solver_prompt_used += "\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM\n'
    text = replace_once(
        text,
        anchor,
        anchor + "    solver_prompt_used = add_compact_arc_skill(solver_prompt_used, args)\n",
        "prompt append",
    )
    structured_arg = '''    parser.add_argument(
        "--structured-synthesis-prompt",
        "--arc2-agent-skill",
        dest="structured_synthesis_prompt",
        action="store_true",
        help=(
            "Use the versioned ARC-2 executable-induction skill prompt, including an "
            "early solver checkpoint and a post-fit ambiguity/generalization audit."
        ),
    )
'''
    text = replace_once(
        text,
        structured_arg,
        structured_arg
        + '    parser.add_argument("--compact-arc-skill", action="store_true", '
          'help="Opt-in compact ARC guidance without an early-write cutoff")\n',
        "evaluator cli",
    )
    main_anchor = "    args.code_only = bool(args.code_only or args.single_code_only)\n"
    text = replace_once(
        text,
        main_anchor,
        main_anchor
        + '    if args.compact_arc_skill and not args.single_code_only:\n'
          '        raise SystemExit("--compact-arc-skill requires --single-code-only")\n'
          '    if args.compact_arc_skill and args.structured_synthesis_prompt:\n'
          '        raise SystemExit("--compact-arc-skill cannot be combined with --arc2-agent-skill")\n',
        "evaluator validation",
    )
    setting = '            "structured_synthesis_prompt": bool(getattr(args, "structured_synthesis_prompt", False)),\n'
    if text.count(setting) < 1:
        raise RuntimeError("evaluator settings anchor missing")
    text = text.replace(setting, setting + "            **compact_arc_skill_identity(args),\n")
    summary_setting = '        "structured_synthesis_prompt": bool(args.structured_synthesis_prompt),\n'
    if summary_setting not in text:
        raise RuntimeError("evaluator summary settings anchor missing")
    text = text.replace(summary_setting, summary_setting + "        **compact_arc_skill_identity(args),\n")
    path.write_text(text)


def patch_runner(path: Path) -> None:
    text = path.read_text()
    structured_arg = '''    parser.add_argument(
        "--structured-synthesis-prompt",
        "--arc2-agent-skill",
        dest="structured_synthesis_prompt",
        action="store_true",
    )
'''
    text = replace_once(
        text,
        structured_arg,
        structured_arg
        + '    parser.add_argument("--compact-arc-skill", action="store_true", '
          'help="Opt-in compact ARC guidance without an early-write cutoff")\n',
        "runner cli",
    )
    parse_anchor = "    if args.early_runnable_hypothesis and not args.autonomous_artifact_contract:\n        parser.error('--early-runnable-hypothesis requires --autonomous-artifact-contract')\n"
    text = replace_once(
        text,
        parse_anchor,
        parse_anchor
        + '    if args.compact_arc_skill and not args.single_code_only:\n'
          '        parser.error("--compact-arc-skill requires --single-code-only")\n'
          '    if args.compact_arc_skill and args.structured_synthesis_prompt:\n'
          '        parser.error("--compact-arc-skill cannot be combined with --arc2-agent-skill")\n',
        "runner validation",
    )
    setting = '            "structured_synthesis_prompt": bool(getattr(args, "structured_synthesis_prompt", False)),\n'
    if text.count(setting) < 1:
        raise RuntimeError("runner settings anchor missing")
    text = text.replace(setting, setting + "            **protocol.compact_arc_skill_identity(args),\n")
    summary_setting = '        "structured_synthesis_prompt": bool(args.structured_synthesis_prompt),\n'
    if summary_setting not in text:
        raise RuntimeError("runner summary settings anchor missing")
    text = text.replace(summary_setting, summary_setting + "        **protocol.compact_arc_skill_identity(args),\n")
    path.write_text(text)


def patch_controller(path: Path) -> None:
    text = path.read_text()
    validation = '''    if type(plan.get("prune_unused_opencode_tools", False)) is not bool:
        raise ValueError("prune_unused_opencode_tools must be a boolean")
'''
    text = replace_once(
        text,
        validation,
        validation
        + '    if type(plan.get("compact_arc_skill", False)) is not bool:\n'
          '        raise ValueError("compact_arc_skill must be a boolean")\n',
        "controller validation",
    )
    anchor = '''        if plan.get("prune_unused_opencode_tools") is True:
            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")
'''
    text = replace_once(
        text,
        anchor,
        anchor
        + '        if plan.get("compact_arc_skill") is True:\n'
          '            run.insert(run.index("--detailed-training-feedback"), "--compact-arc-skill")\n',
        "controller compact flag",
    )
    path.write_text(text)


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    if source_plan.get("run_id") != SOURCE_ID or source_plan.get("query_count") != 63:
        raise RuntimeError("unexpected source run identity")
    if source_plan.get("concurrency") != 15 or source_plan.get("external_budget_seconds") != 3600.0:
        raise RuntimeError("unexpected source compute contract")

    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    patch_evaluator(TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    patch_runner(TARGET / "scripts/run_nvarc_opencode_fallback.py")
    patch_controller(TARGET / "scripts/run_rlm_vision_pair.py")

    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update(
        {
            "run_id": TARGET_ID,
            "experiment": TARGET_ID,
            "remote_output": str(REMOTE / TARGET_ID),
            "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
            "container": "arc-c15-multi-only-compact-skill-s18",
            "predecessor": str(REMOTE / SOURCE_ID),
            "source_run_id": SOURCE_ID,
            "source_bundle": str(SOURCE),
            "compact_arc_skill": True,
            "dispatch_status": "prepared_not_uploaded_not_queued",
            "purpose": (
                "One-factor compact procedural ARC-guidance treatment on the exact frozen "
                "30-task, 63-output all-multi-test panel."
            ),
            "comparison_scope": (
                "Same panel, order, seed, model, server, c15 concurrency, prompts/tools, rescue, "
                "verifier, context and 3600-second clock as the source. The only solver-setting "
                "change is the 488-character compact ARC guidance addendum."
            ),
            "comparison_limit": (
                "One exposed matched seed is a development screen; promotion requires paired "
                "replication and independent confirmation."
            ),
            "promotion_authorized": False,
            "policy_frozen": True,
        }
    )
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(TARGET)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=TARGET, check=True)
    validate_bundle(TARGET)

    code = '''
import json
from pathlib import Path
import run_rlm_vision_pair as controller
plan = json.loads(Path("PLAN.json").read_text())
argv = controller.generation_command(
    plan, plan["arms"][0], Path(plan["remote_output"]) / "text", Path(plan["remote_bundle"])
)
print(json.dumps(argv))
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TARGET / "scripts")
    argv = json.loads(
        subprocess.check_output(["python3", "-c", code], cwd=TARGET, env=env, text=True)
    )
    if argv.count("--compact-arc-skill") != 1:
        raise RuntimeError("generated command does not contain exactly one compact-skill flag")

    evaluator = (TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    compact_sha = hashlib.sha256(
        (
            "Compare training input/output shapes and changed regions, then describe one shared "
            "transformation using color roles and object relations rather than fixed coordinates. "
            "Check an alternative rule against every training pair. Save and training-test a "
            "provisional transform(grid) when you have a coherent hypothesis. If it passes, remove "
            "branches unsupported by the demonstrations and check visible test-input structure "
            "conceptually for an unobserved regime. Let the host execute test inputs."
        ).encode()
    ).hexdigest()
    if compact_sha != "c540c9b23ccb0ce7238cf875015ebfbb1a0879d536441e0fd1734dcf527b1571":
        raise RuntimeError("compact guidance identity changed")
    if "by your sixth tool call" in evaluator[evaluator.index("COMPACT_ARC_SKILL_REQUIREMENT"):evaluator.index("COMPACT_ARC_SKILL_SHA256")]:
        raise RuntimeError("compact treatment contains the rejected forced-write cutoff")

    receipt = {
        "schema": "opencode-c15-multi-only-compact-skill-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "treatment_run_id": TARGET_ID,
        "source_bundle": str(SOURCE),
        "treatment_bundle": str(TARGET),
        "source_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "treatment_manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "compact_arc_skill_sha256": compact_sha,
        "forced_write_cutoff_present": False,
        "task_count": 30,
        "query_count": 63,
        "concurrency": 15,
        "budget_seconds": 3600,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "promotion_authorized": False,
        "generated_argv": argv,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(RECEIPT)


if __name__ == "__main__":
    main()
