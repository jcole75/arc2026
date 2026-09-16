#!/usr/bin/env python3
"""Keep the current 9B pilot's host scores fresh; no inference or dispatch."""
import json
import time

from observe_opencode_teacher_analysis_to_9b_random15_20260909 import (
    CONTROL, _atomic_json, sync_once,
)


def main():
    while True:
        try:
            result = sync_once()
            print(json.dumps({key: result.get(key) for key in (
                "run_id", "status", "completed_tasks", "completed_official_top2_points",
            )}), flush=True)
            if result.get("status") in {"complete", "completed", "failed", "budget_censored"}:
                return
        except Exception as exc:
            error = {"status": "error", "observed_unix": time.time(), "error": str(exc)}
            _atomic_json(CONTROL / "SYNC_HEALTH.json", error)
            print(json.dumps(error), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
