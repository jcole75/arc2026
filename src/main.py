#!/usr/bin/env python3
"""Main solution script for ARC Prize 2026."""

import sys
import time
import os


def _flag_enabled(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _import_unsloth_compat_early() -> None:
    # Keep the notebook parent process unpatched for NVARC inference. Training
    # runs in separate subprocesses after the environment is restored.
    disable_for_nvarc_inference = _flag_enabled("NVARC_DISABLE_UNSLOTH_INFERENCE_IMPORT")
    previous_disable_flag = os.environ.get("ARC_DISABLE_UNSLOTH_IMPORT")
    if disable_for_nvarc_inference:
        os.environ["ARC_DISABLE_UNSLOTH_IMPORT"] = "1"
    try:
        from .modules import unsloth_compat as _  # noqa: F401
    except Exception:
        pass
    finally:
        if disable_for_nvarc_inference:
            if previous_disable_flag is None:
                os.environ.pop("ARC_DISABLE_UNSLOTH_IMPORT", None)
            else:
                os.environ["ARC_DISABLE_UNSLOTH_IMPORT"] = previous_disable_flag


# Import unsloth_compat before any other modules to apply patches early.
_import_unsloth_compat_early()

from .modules.config import SUBMISSION_PATH
from .modules.pipeline_orchestrator import (
    finalize_pipeline,
    initialize_environment,
    load_tasks,
    prepare_initial_state,
    prepare_scaling,
    process_models,
)
from .modules.submission_handler import make_submission


current_run_logger = None


def main() -> None:
    global current_run_logger
    runtime = initialize_environment(time.time())
    current_run_logger = runtime.run_logger

    tasks = load_tasks(runtime)
    if not tasks.all_task_data:
        print("Critical Error: No data loaded.", file=sys.stderr)
        make_submission({}, [], SUBMISSION_PATH)
        return

    state = prepare_initial_state(tasks)
    prepare_scaling(runtime)
    process_models(runtime, tasks, state)
    if getattr(runtime, "pretraining_exit_requested", False):
        print("Pretraining-only run complete; skipping submission finalization.")
        return
    finalize_pipeline(runtime, tasks, state)


if __name__ == "__main__":
    main()
