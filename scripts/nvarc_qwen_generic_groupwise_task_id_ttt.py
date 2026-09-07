#!/usr/bin/env python3
"""Model-neutral entry point for the frozen NVARC Qwen groupwise TTT runner.

The underlying implementation was first frozen during the Qwen 2B study and
therefore has a lineage-specific default receipt schema.  Cross-model pilots
must use this entry point so their receipts do not falsely identify a Qwen 4B
run as Qwen 2B.  The outer pilot preregistration remains responsible for
binding model configuration and weight hashes.
"""

from __future__ import annotations

import nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split as runner


runner.SCHEMA = "nvarc-qwen-groupwise-single-example-task-id-ttt-decode-split-v2"


if __name__ == "__main__":
    raise SystemExit(runner.main())
