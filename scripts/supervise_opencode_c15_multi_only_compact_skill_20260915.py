#!/usr/bin/env python3
"""Wait for both matched runs, seal the compact-guidance result, and refresh UI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
TREATMENT = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
STATUS = ROOT / "eval_out/opencode_c15_multi_only_compact_skill_postprocess_status.json"
RESULT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_result_20260915.json"


def write(status: str, **extra) -> None:
    value = {
        "schema": "opencode-c15-multi-only-compact-skill-postprocess-status-v1",
        "status": status,
        "updated_unix": time.time(),
        "source_run_id": SOURCE,
        "treatment_run_id": TREATMENT,
        **extra,
    }
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATUS)


def main() -> None:
    try:
        write("waiting_for_matched_terminal_observers")
        while not all((ROOT / "eval_out" / run_id / "OBSERVER_TERMINAL.json").is_file()
                      for run_id in (SOURCE, TREATMENT)):
            time.sleep(15)
        write("auditing_persisted_compact_guidance_inputs")
        subprocess.run([
            str(ROOT / ".venv/bin/python"),
            str(ROOT / "scripts/audit_opencode_c15_multi_only_compact_skill_runtime_20260915.py"),
        ], cwd=ROOT, check=True)
        write("sealing_host_scored_matched_result")
        subprocess.run([
            str(ROOT / ".venv/bin/python"),
            str(ROOT / "scripts/report_opencode_c15_multi_only_compact_skill_20260915.py"),
        ], cwd=ROOT, check=True)
        subprocess.run([
            "systemctl", "--user", "restart",
            "arc-opencode-encoding-dashboard-20260905.service",
        ], check=True)
        write("sealed_result_ready_for_decision", result_path=str(RESULT.relative_to(ROOT)))
    except Exception as exc:
        write("failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
