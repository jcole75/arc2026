"""CPU checks for the frozen DRM deterministic-runtime overlay."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from patch_drm_deterministic_runtime import (
    DEFAULT_FINETUNE_NAME,
    DEFAULT_RUNNER_NAME,
    main,
    patch_finetune,
    patch_runner,
)
from patch_drm_runtime_retention import patch_runner as patch_retention


FROZEN_RUNTIME = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "drm569_local_reproduction_20260904/runtime"
)
CURRENT_RUNTIME = (
    Path(__file__).resolve().parents[1] / "drm" / "DenoisingRecursionModels"
)


pytestmark = pytest.mark.skipif(
    not (FROZEN_RUNTIME / DEFAULT_RUNNER_NAME).is_file(),
    reason="frozen DRM runtime is not mounted",
)


def _dict_value(tree: ast.AST, key: str) -> ast.AST:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if isinstance(key_node, ast.Constant) and key_node.value == key:
                return value_node
    raise AssertionError(f"dictionary key not found: {key}")


def test_runner_emits_deterministic_worker_flags_and_report() -> None:
    source = (FROZEN_RUNTIME / DEFAULT_RUNNER_NAME).read_text(encoding="utf-8")
    patched = patch_runner(source)
    compile(patched, DEFAULT_RUNNER_NAME, "exec")

    assert 'default=_env_flag("DRM_TTT_DETERMINISTIC", False)' in patched
    assert (
        'default=_env("DRM_TTT_DETERMINISTIC_SDPA_BACKEND", "flash").lower()'
        in patched
    )
    assert 'env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"' in patched
    assert '"--deterministic",' in patched
    assert '"--deterministic-sdpa-backend",' in patched

    tree = ast.parse(patched)
    spec_value = _dict_value(tree, "deterministic_cuda")
    assert isinstance(spec_value, ast.Call)
    assert isinstance(spec_value.func, ast.Name)
    assert spec_value.func.id == "bool"
    report_value = _dict_value(tree, "ttt_deterministic_cuda")
    assert isinstance(report_value, ast.Attribute)
    assert report_value.attr == "deterministic_ttt"
    backend_value = _dict_value(tree, "ttt_deterministic_sdpa_backend")
    assert isinstance(backend_value, ast.Attribute)
    assert backend_value.attr == "deterministic_sdpa_backend"

    # A second overlay pass must be a no-op so retention and other overlays can
    # compose in either order without duplicating command-line arguments.
    assert patch_runner(patched) == patched


def test_finetune_helper_reports_enabled_flash_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    source = (FROZEN_RUNTIME / DEFAULT_FINETUNE_NAME).read_text(encoding="utf-8")
    patched = patch_finetune(source)
    compile(patched, DEFAULT_FINETUNE_NAME, "exec")

    assert "def _enable_deterministic_cuda" in patched
    assert '"--deterministic"' in patched
    assert '"--deterministic-sdpa-backend"' in patched
    assert "_enable_deterministic_cuda(" in patched

    class FakeCuda:
        def __init__(self) -> None:
            self.flash = False
            self.mem_efficient = True
            self.math = True

        def enable_flash_sdp(self, enabled: bool) -> None:
            self.flash = enabled

        def enable_mem_efficient_sdp(self, enabled: bool) -> None:
            self.mem_efficient = enabled

        def enable_math_sdp(self, enabled: bool) -> None:
            self.math = enabled

        def flash_sdp_enabled(self) -> bool:
            return self.flash

        def mem_efficient_sdp_enabled(self) -> bool:
            return self.mem_efficient

        def math_sdp_enabled(self) -> bool:
            return self.math

    class FakeTorch:
        def __init__(self) -> None:
            self.strict = False
            self.backends = SimpleNamespace(
                cudnn=SimpleNamespace(benchmark=True, deterministic=False),
                cuda=FakeCuda(),
            )

        def use_deterministic_algorithms(self, enabled: bool) -> None:
            self.strict = enabled

        def are_deterministic_algorithms_enabled(self) -> bool:
            return self.strict

    helper = next(
        node
        for node in ast.walk(ast.parse(patched))
        if isinstance(node, ast.FunctionDef)
        and node.name == "_enable_deterministic_cuda"
    )
    fake_torch = FakeTorch()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    namespace = {"Any": object, "os": os, "torch": fake_torch}
    exec(
        compile(
            ast.Module(body=[helper], type_ignores=[]),
            DEFAULT_FINETUNE_NAME,
            "exec",
        ),
        namespace,
    )
    report = namespace["_enable_deterministic_cuda"](sdpa_backend="flash")
    assert report["enabled"] is True
    assert report["sdpa_backend"] == "flash"
    assert report["strict_algorithms"] is True
    assert report["flash_sdp"] is True
    assert report["mem_efficient_sdp"] is False
    assert report["math_sdp"] is False
    assert report["cublas_workspace_config"] == ":4096:8"
    assert fake_torch.backends.cudnn.deterministic is True

    tree = ast.parse(patched)
    report_value = _dict_value(tree, "deterministic_cuda")
    assert isinstance(report_value, ast.Name)
    assert report_value.id == "deterministic_cuda"
    assert '"enabled": True' in patched
    assert '"sdpa_backend": sdpa_backend' in patched
    assert patch_finetune(patched) == patched


def test_cli_writes_only_the_two_surgical_overlays(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for name in (DEFAULT_RUNNER_NAME, DEFAULT_FINETUNE_NAME):
        shutil.copy2(FROZEN_RUNTIME / name, source / name)
    (source / "untouched_runtime_file.py").write_text("sentinel\n", encoding="utf-8")

    output = tmp_path / "overlay"
    assert main(["--source", str(source), "--output", str(output)]) == 0
    assert {path.name for path in output.iterdir()} == {
        DEFAULT_RUNNER_NAME,
        DEFAULT_FINETUNE_NAME,
    }
    for name in (DEFAULT_RUNNER_NAME, DEFAULT_FINETUNE_NAME):
        compile((output / name).read_text(encoding="utf-8"), name, "exec")


def test_current_runtime_is_already_idempotently_patched() -> None:
    runner = (CURRENT_RUNTIME / DEFAULT_RUNNER_NAME).read_text(encoding="utf-8")
    finetune = (CURRENT_RUNTIME / DEFAULT_FINETUNE_NAME).read_text(encoding="utf-8")
    assert patch_runner(runner) == runner
    assert patch_finetune(finetune) == finetune


def test_runner_overlay_composes_with_retention_in_either_order() -> None:
    source = (FROZEN_RUNTIME / DEFAULT_RUNNER_NAME).read_text(encoding="utf-8")
    for composed in (patch_retention(patch_runner(source)), patch_runner(patch_retention(source))):
        compile(composed, DEFAULT_RUNNER_NAME, "exec")
        assert '"--deterministic-sdpa-backend"' in composed
        assert "--cleanup-completed-cohorts" in composed
