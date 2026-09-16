#!/usr/bin/env python3
"""Build the audited v3 attempt-2 pilot with in-budget publication."""
from __future__ import annotations

from pathlib import Path


V2 = Path(__file__).with_name("prepare_opencode_second_guess_diff_30min_v2_20260915.py")


def main() -> None:
    namespace = {"__name__": "v3_builder", "__file__": str(V2)}
    source = V2.read_text()
    source = source.replace("audited v2", "audited v3")
    source = source.replace("_v2", "_v3")
    source = source.replace("-v2", "-v3")
    source = source.replace("gpt6-pro-source-audit-v2", "gpt6-pro-source-audit-v3-alternative-publication")
    source = source.replace("preparation-v2", "preparation-v3")
    source = source.replace(
        '        "primary_candidates=code_final.get(\\"candidates\\"),\\n"\n'
        '        "primary_training_verified=training_verified,\\n",',
        '        "primary_candidates=code_final.get(\\"candidates\\"),\\n"\n'
        '        "primary_execution_receipt=code_final,\\n"\n'
        '        "primary_training_verified=training_verified,\\n",',
    )
    source = source.replace(
        '"end_to_end_optional_deadline": True,',
        '"end_to_end_optional_deadline": True,\n'
        '            "alternative_checkpoint_ack_within_deadline": True,',
    )
    source = source.replace(
        '"purpose": "Audited plumbing/value-density pilot: primary checkpointed before one no-tools solver diff.",',
        '"purpose": "Audited pilot: primary durable before inference and attempt 2 durable inside its 120-second stage.",',
    )
    exec(compile(source, str(V2), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
