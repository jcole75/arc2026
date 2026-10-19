from scripts.dispatch_opencode_loo_priority_full120_20260919 import (
    ROOT,
    local_watcher_commands,
)


def test_dispatch_starts_observer_and_terminal_finalizer():
    commands = local_watcher_commands(
        "run-id", "capped", "arc-loo-priority", "arc-observe-loo-priority"
    )
    assert len(commands) == 2
    assert commands[0] == [
        "systemd-run", "--user", "--unit=arc-observe-loo-priority",
        "--property=KillMode=control-group", "/usr/bin/python3", "-u",
        str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
        "--run-id", "run-id", "--unit", "arc-loo-priority.service",
    ]
    assert commands[1] == [
        "systemd-run", "--user", "--unit=arc-finalize-loo-priority",
        "--property=KillMode=control-group", "/usr/bin/python3", "-u",
        str(ROOT / "scripts/finalize_opencode_loo_priority_run_20260919.py"),
        "--run-id", "run-id", "--variant", "capped", "--wait",
    ]
