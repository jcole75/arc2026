#!/usr/bin/env python3
"""Prepare a label-free matched dev16 first-candidate repair pair for GH200."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


TASK_IDS = [
    "13e47133",
    "135a2760",
    "25d8a9c8",
    "48634b99",
    "4df5b0ae",
    "62c24649",
    "6ecd11f4",
    "780d0b14",
    "7b6016b9",
    "800d221b",
    "855e0971",
    "a395ee82",
    "afe3afe9",
    "d59b0160",
    "e9bb6954",
    "fc7cae8d",
]
USED_BY_RLVR_EVALS = {
    "136b0064", "3ac3eb23", "cb227835", "b91ae062",
    "fea12743", "7b5033c1", "0ca9ddb6", "2697da3f",
    "22eb0ac0", "d37a1ef5", "7c8af763", "252143c9",
    "ac605cbb", "810b9b61", "32e9702f", "281123b4",
}
SEED = 20260921
REMOTE_BASE = Path("/lambda/nfs/east-3/arc2026-drm/runs")
OLD_PREDECESSOR = REMOTE_BASE / "opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1"


def compact_hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def patch_frozen_sources(bundle: Path) -> None:
    budget = bundle / "scripts/run_opencode_fixed_run_budget.py"
    text = budget.read_text(encoding="utf-8")
    old = """        and plan.get(\"task_count\") == 30
        and isinstance(plan.get(\"task_ids\"), list)
        and len(plan[\"task_ids\"]) == 30
"""
    new = """        and type(plan.get(\"task_count\")) is int
        and plan[\"task_count\"] > 0
        and isinstance(plan.get(\"task_ids\"), list)
        and len(plan[\"task_ids\"]) == plan[\"task_count\"]
"""
    if text.count(old) != 1:
        raise RuntimeError("fixed-budget task-count guard did not match exactly once")
    budget.write_text(text.replace(old, new), encoding="utf-8")

    policy = bundle / "scripts/opencode_matched_eval_policy.py"
    text = policy.read_text(encoding="utf-8")
    old_seed = "_PUBLIC_SEED = 20260910"
    if text.count(old_seed) != 1:
        raise RuntimeError("matched-policy seed guard did not match exactly once")
    policy.write_text(text.replace(old_seed, f"_PUBLIC_SEED = {SEED}"), encoding="utf-8")


def write_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {path.relative_to(bundle).as_posix()}")
    manifest = bundle / "SHA256SUMS"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def prepare_arm(
    *, source: Path, output_root: Path, challenges: dict[str, object],
    arm: str, predecessor: Path,
) -> dict[str, object]:
    run_id = f"opencode_qwen38_nvfp4_first_candidate_repair_{arm}_dev16_20260919_v1"
    prepared = output_root / f"{run_id}_prepared"
    if prepared.exists():
        raise FileExistsError(prepared)
    bundle = prepared / "bundle"
    shutil.copytree(source, bundle)
    patch_frozen_sources(bundle)

    panel = {task_id: challenges[task_id] for task_id in TASK_IDS}
    for task_id, task in panel.items():
        tests = task.get("test") if isinstance(task, dict) else None
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"invalid test list for {task_id}")
        if any(set(query) != {"input"} for query in tests):
            raise ValueError(f"query labels present in actor challenge {task_id}")
    baseline = {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task["test"]
        ]
        for task_id, task in panel.items()
    }
    write_json(bundle / "challenges.json", panel)
    write_json(bundle / "empty_baseline.json", baseline)

    challenge_hash = hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest()
    baseline_hash = hashlib.sha256((bundle / "empty_baseline.json").read_bytes()).hexdigest()
    query_count = sum(len(task["test"]) for task in panel.values())
    remote_output = REMOTE_BASE / run_id
    remote_bundle = remote_output / "bundle"
    plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
    plan.update({
        "schema": "opencode-first-candidate-repair-dev16-v1",
        "run_id": run_id,
        "experiment": run_id,
        "container": f"arc-repair-{arm}-dev16-20260919",
        "dispatch_status": "prepared_not_dispatched",
        "challenge_sha256": challenge_hash,
        "empty_baseline_sha256": baseline_hash,
        "panel_manifest_sha256": compact_hash({"task_ids": TASK_IDS}),
        "panel": "rlvr_manifest_development_remaining16_after_two_preregistered_dev8_panels",
        "task_ids": TASK_IDS,
        "task_count": len(TASK_IDS),
        "query_count": query_count,
        "seed": SEED,
        "task_order_seed": SEED,
        "remote_output": str(remote_output),
        "remote_bundle": str(remote_bundle),
        "predecessor": str(predecessor),
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "source": "ARC-AGI-2 official manifest development split; actor inputs only",
        "purpose": "Measure the incremental score-time value of first-candidate thinking repair on the sixteen untouched development tasks.",
        "comparison_scope": "Same label-free dev16, NVFP4/vLLM, seed, challenge order, c15, 65k context, full no-write rescue and one-hour startup-inclusive budget; only first-candidate thinking repair eligibility differs.",
        "comparison_limit": "Task-disjoint development comparison. Query labels are absent from both remote bundles and are used only by the post-terminal host scorer.",
        "disable_first_candidate_thinking_repair": arm == "off",
        "budget_note": "3600s own STARTED to cutoff including model startup; 16 untouched manifest-development tasks / 17 outputs",
    })
    write_json(bundle / "PLAN.json", plan)
    panel_receipt = {
        "schema": "arc2-first-candidate-repair-dev16-panel-v1",
        "selection": "all manifest development tasks remaining after the active and preregistered RLVR dev8 panels; multi-test task first, then task id",
        "task_ids": TASK_IDS,
        "task_count": len(TASK_IDS),
        "query_count": query_count,
        "task_disjoint_from_both_rlvr_eval_panels": not bool(set(TASK_IDS) & USED_BY_RLVR_EVALS),
        "query_labels_present": False,
        "canonical_challenge_sha256": compact_hash(panel),
        "file_challenge_sha256": challenge_hash,
    }
    write_json(bundle / "PANEL.json", panel_receipt)
    manifest_hash = write_manifest(bundle)
    return {
        "arm": arm,
        "run_id": run_id,
        "prepared": str(prepared),
        "remote_output": str(remote_output),
        "remote_bundle": str(remote_bundle),
        "manifest_sha256": manifest_hash,
        "challenge_sha256": challenge_hash,
        "disable_first_candidate_thinking_repair": arm == "off",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--development-challenges", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    source = args.source_bundle.resolve()
    challenges = json.loads(args.development_challenges.read_text(encoding="utf-8"))
    if set(TASK_IDS) & USED_BY_RLVR_EVALS:
        raise RuntimeError("dev16 overlaps an RLVR evaluation panel")
    if not set(TASK_IDS) <= set(challenges):
        raise ValueError("development challenge file is missing preregistered tasks")
    args.output_root.mkdir(parents=True, exist_ok=True)

    on = prepare_arm(
        source=source, output_root=args.output_root, challenges=challenges,
        arm="on", predecessor=OLD_PREDECESSOR,
    )
    off = prepare_arm(
        source=source, output_root=args.output_root, challenges=challenges,
        arm="off", predecessor=Path(on["remote_output"]),
    )
    receipt = {
        "schema": "opencode-first-candidate-repair-dev16-pair-preparation-v1",
        "status": "prepared_not_dispatched",
        "question": "Does first-candidate thinking repair improve correct top-2 outputs per charged hour beyond the otherwise identical full rescue policy?",
        "treatment": on,
        "control": off,
        "panel": {
            "task_ids": TASK_IDS,
            "task_count": len(TASK_IDS),
            "query_count": sum(len(challenges[x]["test"]) for x in TASK_IDS),
            "task_disjoint_from_both_rlvr_eval_panels": True,
            "query_labels_deployed": False,
        },
        "one_changed_setting": "disable_first_candidate_thinking_repair: false versus true",
        "execution_order": "repair-on first, repair-off second; cold startup charged to each arm",
        "promotion_rule": "Require strictly more correct top-2 outputs per charged hour with repair on, no lower task-macro top-2, and no protocol or routing failure. Report this panel separately from exposed public30 evidence.",
    }
    write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
