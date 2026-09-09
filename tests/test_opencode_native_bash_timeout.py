"""Explicit native-tool timeout policy crosses sandbox boundaries safely."""
import argparse

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as protocol
from src.modules import opencode_arc_runner as runner


KEY = "OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS"


def test_runtime_notice_preserves_historical_default_prompt():
    assert protocol.rlm_runtime_budget_notice(argparse.Namespace()) == ''
    assert protocol.rlm_runtime_budget_notice(argparse.Namespace(
        rlm_helper_max_tokens=8192, rlm_helper_wall_seconds=90,
        opencode_bash_default_timeout_ms=None,
    )) == ''


def test_runtime_notice_explains_actual_long_helper_and_outer_limit():
    notice = protocol.rlm_runtime_budget_notice(argparse.Namespace(
        rlm_helper_max_tokens=32768, rlm_helper_wall_seconds=None,
        opencode_bash_default_timeout_ms=300000,
    ))
    assert '32768 tokens' in notice
    assert 'no helper-specific wall cap' in notice
    assert '300 seconds' in notice
    assert 'per-call timeout overrides' in notice
    assert 'Task deadlines and transport limits still apply' in notice
    assert '8192' not in notice and '90 seconds' not in notice


def test_runtime_notice_does_not_invent_unspecified_native_timeout():
    notice = protocol.rlm_runtime_budget_notice(argparse.Namespace(
        rlm_helper_wall_seconds=240,
    ))
    assert '240 seconds' in notice
    assert '8192 tokens' in notice
    assert 'Bash default' not in notice


def test_default_does_not_inherit_ambient_native_timeout(monkeypatch):
    monkeypatch.setenv(KEY, "300000")
    assert runner.native_bash_timeout_env(None) == {}
    assert protocol.native_bash_timeout_identity(argparse.Namespace()) == {}
    assert runner.native_bash_timeout_env(300000) == {KEY: "300000"}
    assert protocol.native_bash_timeout_identity(
        argparse.Namespace(opencode_bash_default_timeout_ms=300000)
    ) == {"opencode_bash_default_timeout_ms": 300000}


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "300000", 2_147_483_548, 2_147_483_648])
def test_runtime_rejects_invalid_or_overflowing_native_timers(value):
    with pytest.raises(ValueError):
        runner.native_bash_timeout_env(value)


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", "2147483548", "2147483648", True])
def test_cli_rejects_invalid_native_timers(value):
    with pytest.raises(argparse.ArgumentTypeError):
        protocol.parse_opencode_bash_timeout_ms(value)


@pytest.mark.parametrize("mode", ["isolated", "host"])
def test_bubblewrap_receives_only_explicit_native_timer(tmp_path, mode):
    binary = tmp_path / "opencode"
    binary.touch()
    relay = tmp_path / "relay"
    relay.mkdir()
    kwargs = dict(
        scratch_dir=tmp_path / "task", relay_dir=relay, model="fake/model",
        port=12345, opencode_bin=str(binary), bwrap_bin="/bin/true",
        prompt="synthetic", network_mode=mode,
    )
    default = runner.build_opencode_sandbox_command(**kwargs)
    assert KEY not in default
    configured = runner.build_opencode_sandbox_command(
        **kwargs, bash_default_timeout_ms=300000
    )
    index = configured.index(KEY)
    assert configured[index - 1:index + 2] == ["--setenv", KEY, "300000"]
    assert configured.index("--clearenv") < index
