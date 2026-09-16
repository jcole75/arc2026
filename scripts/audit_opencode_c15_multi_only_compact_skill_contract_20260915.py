#!/usr/bin/env python3
"""Audit the frozen compact-guidance bundle before its model starts."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
TREATMENT = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
SOURCE_BUNDLE = RUNS / f"{SOURCE}_prepared/bundle"
TREATMENT_BUNDLE = RUNS / f"{TREATMENT}_prepared/bundle"
OUT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_contract_20260915.json"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_files(bundle: Path) -> dict[str, str]:
    values = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        values[name.lstrip("* ")] = digest
    return values


def constant(source: str, name: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                break
            return value
    raise RuntimeError(f"string constant not found: {name}")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    for bundle in (SOURCE_BUNDLE, TREATMENT_BUNDLE):
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    source_plan = read(SOURCE_BUNDLE / "PLAN.json")
    treatment_plan = read(TREATMENT_BUNDLE / "PLAN.json")
    invariant_keys = (
        "challenge_sha256", "seed", "concurrency", "task_count", "query_count",
        "external_budget_seconds", "root_context_size", "root_output_limit",
        "model", "model_id", "compaction_policy", "repeated_observation_guard",
        "repeated_observation_guard_policy", "no_write_rescue_timeout",
        "no_write_rescue_variant", "no_write_rescue_max_steps",
        "no_write_rescue_disable_thinking", "solver_tool_first",
        "max_unmodified_solver_steps", "job_order", "task_ids", "order_seed",
        "task_order_seed", "query_labels_deployed", "query_outputs_on_remote",
    )
    mismatches = {key: [source_plan.get(key), treatment_plan.get(key)]
                  for key in invariant_keys if source_plan.get(key) != treatment_plan.get(key)}
    if mismatches:
        raise RuntimeError(f"frozen invariant mismatch: {mismatches}")
    if source_plan.get("compact_arc_skill") is True or treatment_plan.get("compact_arc_skill") is not True:
        raise RuntimeError("treatment flag is not isolated")

    source_manifest = manifest_files(SOURCE_BUNDLE)
    treatment_manifest = manifest_files(TREATMENT_BUNDLE)
    data_files = ("challenges.json", "empty_baseline.json", "task_order_manifest.json")
    data_hashes = {}
    for name in data_files:
        left, right = sha(SOURCE_BUNDLE / name), sha(TREATMENT_BUNDLE / name)
        if left != right:
            raise RuntimeError(f"frozen data/config differs: {name}")
        data_hashes[name] = left

    evaluator_name = "scripts/eval_opencode_precommit_reconcile_arc2.py"
    source_text = (SOURCE_BUNDLE / evaluator_name).read_text()
    treatment_text = (TREATMENT_BUNDLE / evaluator_name).read_text()
    guidance = constant(treatment_text, "COMPACT_ARC_SKILL_REQUIREMENT")
    guidance_sha = hashlib.sha256(guidance.encode()).hexdigest()
    expected_sha = "c540c9b23ccb0ce7238cf875015ebfbb1a0879d536441e0fd1734dcf527b1571"
    if guidance_sha != expected_sha:
        raise RuntimeError("compact guidance identity changed")
    injection = "solver_prompt_used = add_compact_arc_skill(solver_prompt_used, args)"
    if source_text.count(injection) != 0 or treatment_text.count(injection) != 1:
        raise RuntimeError("compact guidance is not injected exactly once")
    if treatment_text.count("def add_compact_arc_skill(") != 1:
        raise RuntimeError("compact guidance helper count changed")
    argv = read(ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_preparation_20260915.json")["generated_argv"]
    if argv.count("--compact-arc-skill") != 1:
        raise RuntimeError("generated command does not enable compact guidance exactly once")

    common = sorted(source_manifest.keys() & treatment_manifest.keys())
    changed = [name for name in common if source_manifest[name] != treatment_manifest[name]]
    expected_changed = [
        "PLAN.json", evaluator_name, "scripts/run_nvarc_opencode_fallback.py",
        "scripts/run_rlm_vision_pair.py",
    ]
    # SHA256SUMS is the manifest container and is deliberately not listed within itself.
    if changed != sorted(expected_changed):
        raise RuntimeError(f"unexpected frozen payload changes: {changed}")
    result = {
        "schema": "opencode-c15-multi-only-compact-skill-contract-audit-v1",
        "status": "passed_before_treatment_started",
        "generated_unix": time.time(),
        "source_run_id": SOURCE,
        "treatment_run_id": TREATMENT,
        "compact_guidance": {
            "characters": len(guidance),
            "words": len(guidance.split()),
            "sha256": guidance_sha,
            "injection_count_in_source": source_text.count(injection),
            "injection_count_in_treatment": treatment_text.count(injection),
            "generated_flag_count": argv.count("--compact-arc-skill"),
        },
        "matched_invariants": list(invariant_keys),
        "identical_frozen_data_sha256": data_hashes,
        "changed_manifest_members": changed,
        "change_interpretation": {
            evaluator_name: "defines, appends, and records compact guidance",
            "scripts/run_nvarc_opencode_fallback.py": "parses and records the treatment flag",
            "scripts/run_rlm_vision_pair.py": "forwards the treatment flag",
            "PLAN.json": "changes run identity, paths, predecessor, and compact treatment flag",
        },
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "limit": "Static frozen-bundle audit. Forwarded wire payload must still be checked after the treatment begins.",
    }
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, OUT)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
