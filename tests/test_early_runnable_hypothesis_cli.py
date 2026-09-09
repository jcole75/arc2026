from __future__ import annotations

import sys

import pytest


def _required_fallback_argv() -> list[str]:
    return [
        "run_nvarc_opencode_fallback.py",
        "--challenges", "challenges.json",
        "--nvarc-submission", "submission.json",
        "--output", "output.json",
        "--scratch-root", "scratch",
    ]


def _required_evaluator_argv() -> list[str]:
    return [
        "eval_opencode_precommit_reconcile_arc2.py",
        "--scratch-root", "scratch",
        "--output", "output.json",
    ]


@pytest.mark.parametrize("module_name, argv_factory", [
    ("scripts.run_nvarc_opencode_fallback", _required_fallback_argv),
    ("scripts.eval_opencode_precommit_reconcile_arc2", _required_evaluator_argv),
])
def test_early_runnable_hypothesis_cli_defaults_off_and_rejects_unpaired(
    monkeypatch, module_name, argv_factory
):
    module = __import__(module_name, fromlist=["parse_args"])
    argv = argv_factory()
    monkeypatch.setattr(sys, "argv", argv)
    assert module.parse_args().early_runnable_hypothesis is False

    monkeypatch.setattr(sys, "argv", argv + ["--early-runnable-hypothesis"])
    with pytest.raises(SystemExit):
        module.parse_args()


@pytest.mark.parametrize("module_name, argv_factory", [
    ("scripts.run_nvarc_opencode_fallback", _required_fallback_argv),
    ("scripts.eval_opencode_precommit_reconcile_arc2", _required_evaluator_argv),
])
def test_early_runnable_hypothesis_cli_accepts_explicit_contract(
    monkeypatch, module_name, argv_factory
):
    module = __import__(module_name, fromlist=["parse_args"])
    monkeypatch.setattr(
        sys,
        "argv",
        argv_factory() + ["--autonomous-artifact-contract", "--early-runnable-hypothesis"],
    )
    args = module.parse_args()
    assert args.autonomous_artifact_contract is True
    assert args.early_runnable_hypothesis is True
