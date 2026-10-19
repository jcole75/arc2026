#!/usr/bin/env python3
"""Run the frozen current ARC harness in an offline OpenCode sandbox."""

import os
import runpy
import sys
from pathlib import Path
from rlvr_harness_contract import validate_scheduler_contract


SOURCE = Path(os.environ["ARC_RLVR_SOURCE"])
SETUP = Path(os.environ["ARC_RLVR_SETUP"])
validate_scheduler_contract(SOURCE)
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "scripts"))
from src.modules import opencode_arc_runner as harness

original = harness.build_opencode_sandbox_command


def offline_command(*args, **kwargs):
    command = original(*args, **kwargs)
    if "--unshare-net" not in command or "--clearenv" not in command:
        raise RuntimeError("the native network-isolated sandbox is required")
    position = command.index("--chdir")
    settings = {
        "OPENCODE_PURE": "1",
        "NPM_CONFIG_OFFLINE": "true",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
    }
    additions = [value for key, item in settings.items() for value in ("--setenv", key, item)]
    command[position:position] = [
        "--ro-bind", str(SETUP / "native_r4/offline_config"),
        "/workspace/.config/opencode", *additions,
    ]
    return command


harness.build_opencode_sandbox_command = offline_command
if __name__ == "__main__":
    runpy.run_path(str(SOURCE / "scripts/run_nvarc_opencode_fallback.py"), run_name="__main__")
