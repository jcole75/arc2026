#!/usr/bin/env python3
"""Upload and queue the audited v3 attempt-2 feasibility pilot."""
from __future__ import annotations

from pathlib import Path


V2 = Path(__file__).with_name("dispatch_opencode_second_guess_diff_30min_v2_20260915.py")


def main() -> None:
    namespace = {"__name__": "v3_dispatch", "__file__": str(V2)}
    source = V2.read_text()
    source = source.replace("audited v2", "audited v3")
    source = source.replace("_v2", "_v3")
    source = source.replace("-v2", "-v3")
    source = source.replace("gpt6-pro-source-audit-v2", "gpt6-pro-source-audit-v3-alternative-publication")
    source = source.replace("dispatch-v2", "dispatch-v3")
    exec(compile(source, str(V2), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
