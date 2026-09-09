from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/preflight_opencode_workspace_path_policy_20260909.py"
SPEC = importlib.util.spec_from_file_location("workspace_path_preflight", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
audit_bundle = MODULE.audit_bundle


def _bundle(tmp_path: Path, *, bad_prompt: bool = False) -> Path:
    root = tmp_path / "bundle"
    for relative in (
        "src/modules/opencode_arc_runner.py",
        "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "scripts/arc_rlm_support.py",
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
    (root / "src/modules/opencode_arc_runner.py").write_text(
        '"external_directory": "deny"\n'
        '"--tmpfs", "/tmp"\n'
        '"--dir", "/workspace"\n'
        '"--bind", "scratch", "/workspace"\n'
        '"--chdir", "/workspace"\n'
        '"--pure"\n"--auto"\n'
        '"TMPDIR": "/workspace/.tmp"\n'
        '"TMP": "/workspace/.tmp"\n'
        '"TEMP": "/workspace/.tmp"\n',
        encoding="utf-8",
    )
    prompt = (
        "Implement solver.py and run python3 tests.py. "
        "Work from the current workspace using relative file paths; "
        "do not probe absolute host paths."
    )
    if bad_prompt:
        prompt += " Put scratch in /tmp/opencode/analyze.py."
    (root / "scripts/eval_opencode_precommit_reconcile_arc2.py").write_text(
        prompt, encoding="utf-8"
    )
    (root / "scripts/arc_rlm_support.py").write_text(
        "Save the final transform in solver.py and verify with tests.py.",
        encoding="utf-8",
    )
    return root


def test_static_preflight_passes_for_workspace_relative_contract(tmp_path):
    report = audit_bundle(_bundle(tmp_path))
    assert report["status"] == "passed"
    assert report["failed_checks"] == []
    assert report["read_only"] is True
    assert report["gpu_dispatched"] is False
    assert report["remote_mutation"] is False


def test_static_preflight_recognizes_nested_tmpfs_exception(tmp_path):
    root = _bundle(tmp_path)
    runner = root / "src/modules/opencode_arc_runner.py"
    runner.write_text(
        '{"permission": {"*": "allow", "external_directory": '
        '{"*": "deny", "/tmp/opencode/*": "allow"}}}\n'
        '# "--tmpfs", "/tmp"\n'
        '# "--bind", "scratch", "/workspace"\n'
        '# "--chdir", "/workspace"\n'
        '# "--pure"\n# "--auto"\n'
        '# "TMPDIR": "/workspace/.tmp"\n'
        '# "TMP": "/workspace/.tmp"\n'
        '# "TEMP": "/workspace/.tmp"\n',
        encoding="utf-8",
    )
    report = audit_bundle(root)
    assert report["status"] == "passed"
    assert report["failed_checks"] == []


def test_static_preflight_does_not_match_unrelated_nested_deny(tmp_path):
    root = _bundle(tmp_path)
    runner = root / "src/modules/opencode_arc_runner.py"
    runner.write_text(
        '# "external_directory", {"*": "deny"}\n'
        '# "other", {"*": "deny"}\n'
        '# "--tmpfs", "/tmp"\n'
        '# "--bind", "scratch", "/workspace"\n'
        '# "--chdir", "/workspace"\n'
        '# "--pure"\n# "--auto"\n'
        '# "TMPDIR": "/workspace/.tmp"\n'
        '# "TMP": "/workspace/.tmp"\n'
        '# "TEMP": "/workspace/.tmp"\n',
        encoding="utf-8",
    )
    report = audit_bundle(root)
    assert report["status"] == "attention"
    assert "external_directory_denied" in report["failed_checks"]


def test_static_preflight_flags_tmp_opencode_prompt_regression(tmp_path):
    report = audit_bundle(_bundle(tmp_path, bad_prompt=True))
    assert report["status"] == "attention"
    assert "prompt_does_not_recommend_tmp_opencode" in report["failed_checks"]


def test_static_preflight_flags_missing_source(tmp_path):
    root = _bundle(tmp_path)
    (root / "scripts/arc_rlm_support.py").unlink()
    report = audit_bundle(root)
    assert report["status"] == "attention"
    assert report["missing_sources"] == ["scripts/arc_rlm_support.py"]
