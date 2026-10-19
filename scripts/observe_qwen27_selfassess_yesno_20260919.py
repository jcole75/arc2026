#!/usr/bin/env python3
"""Mirror the queued GH200 YES/NO screen until its terminal receipt is durable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
RUN_ID = "qwen27_selfassess_yesno_public30_d4x4_20260919_v1"
UNIT = "arc-qwen27-selfassess-yesno-public30-d4x4-20260919-v1.service"


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--unit", default=UNIT)
    parser.add_argument("--skip-historical-analysis", action="store_true")
    args = parser.parse_args()
    remote = f"/lambda/nfs/east-3/arc2026-drm/runs/{args.run_id}"
    local = ROOT / "eval_out" / args.run_id
    failures = 0
    while True:
        try:
            local.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "rsync", "-a", "--exclude=bundle", "-e",
                "ssh -o BatchMode=yes -o ConnectTimeout=8",
                f"{HOST}:{remote}/", str(local) + "/",
            ], check=True, timeout=120)
            state = subprocess.check_output([
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST,
                "systemctl", "--user", "show", args.unit, "-p", "ActiveState", "--value",
            ], text=True, timeout=15).strip()
            failures = 0
            (local / "OBSERVER_WARNING.json").unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError) as exc:
            failures += 1
            write(local / "OBSERVER_WARNING.json", {
                "unix": time.time(), "failures": failures, "error": repr(exc),
            })
            time.sleep(min(60, failures * 15))
            continue
        if (local / "TERMINAL").exists() or (local / "FAILED").exists():
            analysis_status = "not_run_screen_failed"
            if (local / "TERMINAL").exists() and not args.skip_historical_analysis:
                subprocess.run([
                    str(ROOT / ".venv/bin/python"),
                    str(ROOT / "scripts/analyze_qwen27_selfassess_votes_20260919.py"),
                ], check=True, timeout=120)
                analysis_status = "complete"
            elif (local / "TERMINAL").exists():
                analysis_status = "skipped_for_fresh_panel"
            write(local / "OBSERVER_TERMINAL.json", {
                "unix": time.time(), "unit_state": state,
                "complete": (local / "TERMINAL").exists(),
                "retrospective_analysis": analysis_status,
            })
            return 0
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
