#!/usr/bin/env python3
"""Wait for the all-multi-test run and seal its host-scored result."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1"
STATUS = ROOT / "eval_out/opencode_c15_multi_only_preserve_current_postprocess_status.json"
RESULT = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_result_20260915.json"


def write(status: str, **extra) -> None:
    value = {
        "schema": "opencode-c15-multi-only-postprocess-status-v1",
        "status": status,
        "updated_unix": time.time(),
        "run_id": RUN_ID,
        **extra,
    }
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(STATUS)


def main() -> None:
    try:
        write("waiting_for_source_and_treatment_terminal_observers")
        while not all((ROOT / "eval_out" / run_id / "OBSERVER_TERMINAL.json").is_file()
                      for run_id in (SOURCE_ID, RUN_ID)):
            time.sleep(15)
        write("auditing_shared_prompt_runtime_contract")
        subprocess.run([
            str(ROOT / ".venv/bin/python"),
            str(ROOT / "scripts/audit_opencode_c15_multi_only_shared_prompt_20260915.py"),
        ], cwd=ROOT, check=True)
        write("sealing_host_scored_all_multi_test_result")
        subprocess.run([
            str(ROOT / ".venv/bin/python"),
            str(ROOT / "scripts/report_opencode_c15_multi_only_preserve_current_20260915.py"),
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
