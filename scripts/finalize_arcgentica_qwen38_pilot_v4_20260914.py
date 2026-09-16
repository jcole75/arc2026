#!/usr/bin/env python3
"""Build the Pro result packet after the v4 observer records terminal state."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/jcole75/arc2026")
STATUS = ROOT / "eval_out/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4/DASHBOARD_STATUS.json"


def main() -> None:
    while True:
        try:
            status = json.loads(STATUS.read_text()).get("status")
        except (OSError, ValueError):
            status = None
        if status in {"complete", "infrastructure_failure"}:
            break
        time.sleep(30)
    subprocess.run(
        ["/usr/bin/python3", str(ROOT / "scripts/prepare_gpt6_pro_compaction_arcgentica_results_packet_20260914.py")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
