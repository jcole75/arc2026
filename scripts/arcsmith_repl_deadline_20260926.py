#!/usr/bin/env python3
"""Apply the narrowly scoped finite-deadline REPL idle-timeout repair.

The v12 ARCsmith bundle used SERVER_IDLE_SECONDS (20 minutes) as the
accept(2) timeout even when a task supplied a finite deadline.  A model
pause longer than 20 minutes therefore retired a still-live namespace.  This
module is intentionally a source callback rather than a replacement REPL:
the notebook builder passes the exact frozen v12 source here and receives the
same source with only its finite-deadline accept timeout changed to the
remaining task lifetime.  The historical 20-minute timeout remains the
fallback for an unlimited or malformed configuration.
"""
from __future__ import annotations

import hashlib


FROZEN_V12_REPL_SHA256 = (
    "a1101bee2c19ba6306ee9485fbc336fffaaa10ee678698b454e77ff7bd03e5df"
)
PATCHED_V12_REPL_SHA256 = (
    "de48bea631dc81fe0d03bbb41ee02cc9aa5c7b4b9315674bd8a2702b7cf800b0"
)
PATCH_NAME = "arcsmith_repl_idle_timeout_20260926"


def patch_repl_idle_timeout(text: str) -> str:
    """Patch the exact v12 REPL while preserving all other behavior.

    The hash guard is deliberate: this callback must not silently graft this
    repair onto the newer working-tree REPL, whose lifecycle and ledger code
    are a separate change.  Both finite accept sites are covered: the first
    accept before any cell and each accept after a cell.  Unlimited tasks keep
    SERVER_IDLE_SECONDS and malformed finite configurations keep the
    original 1200-second fallback.
    """
    if not isinstance(text, str):
        raise TypeError("REPL source must be text")
    source_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if source_sha256 == PATCHED_V12_REPL_SHA256 and PATCH_NAME in text:
        # Keep the callback idempotent for local notebook assembly checks.
        compile(text, "arc_training_repl.py", "exec")
        return text
    if source_sha256 != FROZEN_V12_REPL_SHA256:
        raise ValueError(
            "frozen v12 REPL hash mismatch: expected "
            f"{FROZEN_V12_REPL_SHA256}, got {source_sha256}"
        )

    finite_branch = """        try:
            task_deadline = float(config.get('deadline_unix')) + 10.0
            server_idle_timeout = SERVER_IDLE_SECONDS
        except (TypeError, ValueError):
            server_idle_timeout = 1200
"""
    finite_branch_repair = """        try:
            task_deadline = float(config.get('deadline_unix')) + 10.0
            # Finite tasks stay available through long model/compaction gaps.
            # SERVER_IDLE_SECONDS remains the unlimited-task fallback below.
            server_idle_timeout = max(0.1, task_deadline - time.time())
        except (TypeError, ValueError):
            # A malformed finite deadline retains the historical safe bound.
            server_idle_timeout = 1200
"""
    if text.count(finite_branch) != 1:
        raise ValueError("frozen v12 finite-deadline branch changed")
    text = text.replace(finite_branch, finite_branch_repair, 1)

    finite_loop = """                    # Do not turn a 480-second stage deadline into a 20-minute
                    # detached-server lifetime after every accepted cell.
                    server.settimeout(min(SERVER_IDLE_SECONDS, max(0.1, remaining)))
"""
    finite_loop_repair = """                    # Honor the finite task lifetime; do not retire the
                    # namespace merely because a model/compaction gap exceeds
                    # the unlimited-task fallback.
                    server.settimeout(max(0.1, remaining))
"""
    if text.count(finite_loop) != 1:
        raise ValueError("frozen v12 finite accept loop changed")
    text = text.replace(finite_loop, finite_loop_repair, 1)

    # Leave an auditable marker in the generated inline source without
    # changing protocol state, request handling, or namespace semantics.
    marker = (
        "# ARCsmith REPL lifecycle repair: finite deadline controls accept timeout.\n"
        f"# Provenance: {PATCH_NAME}; source {FROZEN_V12_REPL_SHA256}.\n"
    )
    shebang = "#!/usr/bin/env python3\n"
    if not text.startswith(shebang):
        raise ValueError("frozen v12 REPL lacks its shebang")
    text = text.replace(shebang, shebang + marker, 1)
    compile(text, "arc_training_repl.py", "exec")
    return text


__all__ = [
    "FROZEN_V12_REPL_SHA256", "PATCHED_V12_REPL_SHA256", "PATCH_NAME",
    "patch_repl_idle_timeout",
]
