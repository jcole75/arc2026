#!/usr/bin/env python3
"""Push the exact private L4x4 v23 notebook under a fail-closed authorization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v23-coverage-kaggle.ipynb"
GENERATOR = ROOT / "scripts/create_opencode_qwen38_standalone_v23_coverage_notebook.py"
PLAN = ROOT / "docs/experiments/qwen38_kaggle_v23_standard_noprecommit_1200_plan_20260830.json"
DEFAULT_GATE = ROOT / "eval_out/qwen38_kaggle_v23_push_gate_20260830.json"
KERNEL_ID = "jcole75/opencode-qwen3-8-l4x4-v23-coverage"
TITLE = "OpenCode Qwen3.8 L4x4 v23 Coverage"


def _approved_gate(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"terminal v23 push gate is missing: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise SystemExit("terminal v23 push gate is not a JSON object")
    protocol = value.get("protocol")
    if protocol == "qwen38-kaggle-v23-visible-smoke-push-authorization-v1":
        if value.get("approved") is not True or value.get("decision") != "push_visible_smoke_only":
            raise SystemExit("visible-smoke authorization did not approve this notebook")
        if value.get("submission_authorized") is not False:
            raise SystemExit("visible-smoke authorization must explicitly forbid submission")
        notebook = value.get("notebook") or {}
        if notebook.get("passed") is not True:
            raise SystemExit("visible-smoke notebook identity gate is incomplete")
        metrics = value.get("metrics") or {}
        if metrics.get("successful_forbidden_executions") != 0:
            raise SystemExit("visible-smoke authorization records forbidden executions")
        value["authorization_type"] = "visible_smoke_only"
        return value
    if protocol != "qwen38-kaggle-v23-terminal-push-gate-v1":
        raise SystemExit("v23 push authorization protocol mismatch")
    if value.get("approved") is not True or value.get("decision") != "push_exact_v23_candidate":
        raise SystemExit("terminal v23 push gate did not approve this notebook")
    reliability = value.get("reliability") or {}
    if not all(
        reliability.get(key) is True
        for key in (
            "full_15_task_25_query_panels",
            "independent_terminal_scores",
        )
    ):
        raise SystemExit("terminal v23 push gate reliability contract is incomplete")
    if reliability.get("successful_forbidden_executions") != 0:
        raise SystemExit("terminal v23 push gate records forbidden executions")
    value["authorization_type"] = "terminal_candidate"
    return value


def _verify_generated_notebook() -> str:
    notebook = json.loads(SOURCE.read_text())
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    metadata = notebook.get("metadata") or {}
    if (metadata.get("arc2026_v23_coverage") or {}).get("plan_sha256") != plan_sha:
        raise SystemExit("generated notebook/plan SHA-256 mismatch")
    kaggle = metadata.get("kaggle") or {}
    if kaggle.get("accelerator") != "nvidiaL4" or kaggle.get("isInternetEnabled") is not False:
        raise SystemExit("generated notebook is not offline NvidiaL4")
    source = "".join(
        "".join(cell.get("source") or [])
        if isinstance(cell.get("source"), list)
        else str(cell.get("source") or "")
        for cell in notebook.get("cells") or []
    )
    return hashlib.sha256(source.encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-report", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument("--min-remaining-gpu-hours", type=float, default=1.0)
    args = parser.parse_args()
    gate = _approved_gate(args.gate_report)
    subprocess.run([sys.executable, str(GENERATOR)], cwd=ROOT, check=True)
    source_sha = _verify_generated_notebook()
    print("Approved push authorization:", args.gate_report)
    print("Authorization type:", gate["authorization_type"])
    if gate["authorization_type"] == "visible_smoke_only":
        print("Submission authorized: false; this push is an actual-L4 visible smoke only")
    else:
        candidate = gate["confirm"]["standard_noprecommit_candidate"]
        control = gate["confirm"]["capped_pre24k_control"]
        print(
            "Gate official confirm delta:",
            candidate["official_top2_points"] - control["official_top2_points"],
        )
    print("Exact notebook cell-source SHA256:", source_sha)
    command = [
        sys.executable,
        str(ROOT / "scripts/push_opencode_qwen38_standalone_kernel.py"),
        "--source",
        str(SOURCE),
        "--kernel-id",
        KERNEL_ID,
        "--title",
        TITLE,
        "--timeout",
        str(args.timeout),
        "--min-remaining-gpu-hours",
        str(args.min_remaining_gpu_hours),
    ]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
