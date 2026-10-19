from __future__ import annotations

from pathlib import Path
from subprocess import CompletedProcess
import sys
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import push_kaggle_kernel as push


def test_resolve_pushed_kernel_id_uses_success_url_slug() -> None:
    requested = "jcole75/opencode-l4-speed-benchmark-20260922"
    stdout = (
        "Kernel version 1 successfully pushed. Please check progress at "
        "https://www.kaggle.com/code/jcole75/opencode-l4x4-serving-speed-audit-20260922"
    )
    stderr = "Your kernel title does not resolve to the specified id. See https://en.wikipedia.org/wiki/Clean_URL#Slug"

    assert push._resolve_pushed_kernel_id(requested, stdout, stderr) == (
        "jcole75/opencode-l4x4-serving-speed-audit-20260922"
    )


def test_resolve_pushed_kernel_id_falls_back_when_cli_has_no_code_url() -> None:
    requested = "jcole75/opencode-l4-speed-benchmark-20260922"

    assert push._resolve_pushed_kernel_id(requested, "push complete", "") == requested


def test_main_pulls_and_verifies_canonical_kernel_id_after_push(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    requested = "jcole75/opencode-l4-speed-benchmark-20260922"
    canonical = "jcole75/opencode-l4x4-serving-speed-audit-20260922"
    source = tmp_path / "source.ipynb"
    source.write_text("{}")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "kernel-metadata.json").write_text("{}")

    args = SimpleNamespace(
        source=source.name,
        output_dir="dist",
        kernel_id=requested,
        title="OpenCode L4x4 Serving Speed Audit 20260922",
        competition_sources=[],
        dataset_sources=[],
        kernel_sources=[],
        model_sources=[],
        no_default_models=True,
        machine_shape=None,
        docker_image=None,
        docker_image_pinning_type=None,
        no_default_datasets=True,
        cpu=True,
        tpu=False,
        offline=True,
        public=False,
        timeout=None,
        accelerator=None,
        min_remaining_gpu_hours=None,
    )
    pulled_ids: list[str] = []
    verified_ids: list[str | None] = []

    monkeypatch.setattr(push, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(push, "parse_args", lambda: args)
    monkeypatch.setattr(push, "setup_kaggle_credentials", lambda: True)
    monkeypatch.setattr(push, "_ensure_kaggle_module_cli", lambda: True)
    monkeypatch.setattr(push, "export_kernel_bundle", lambda **_: bundle)
    monkeypatch.setattr(
        push,
        "_run_kaggle",
        lambda *_args, **_kwargs: CompletedProcess(
            args=["kaggle"],
            returncode=0,
            stdout=(
                "Kernel version 1 successfully pushed. Please check progress at "
                f"https://www.kaggle.com/code/{canonical}"
            ),
            stderr="",
        ),
    )

    def fake_pull(kernel_id: str) -> tuple[dict, str | None]:
        pulled_ids.append(kernel_id)
        return {}, None

    def fake_verify(*_args, expected_kernel_id: str | None = None, **_kwargs) -> list[str]:
        verified_ids.append(expected_kernel_id)
        return []

    monkeypatch.setattr(push, "_pull_remote_kernel_metadata", fake_pull)
    monkeypatch.setattr(push, "_verify_remote_kernel_bundle", fake_verify)

    assert push.main() == 0
    assert pulled_ids == [canonical]
    assert verified_ids == [canonical]
