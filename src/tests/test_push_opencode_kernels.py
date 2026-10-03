from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("script_name", "generator_name"),
    [
        (
            "push_nvarc_opencode_kernel",
            "create_nvarc_opencode_ensemble_notebook.py",
        ),
        (
            "push_opencode_qwen38_standalone_kernel",
            "create_opencode_qwen38_standalone_notebook.py",
        ),
    ],
)
def test_default_push_regenerates_notebook_before_export(
    monkeypatch, script_name: str, generator_name: str
):
    module = _load_script(script_name)
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: SimpleNamespace(
            source=module.DEFAULT_SOURCE,
            kernel_id="jcole75/test-kernel",
            title="test",
            timeout=60,
            min_remaining_gpu_hours=50.0,
            public=False,
        ),
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    assert module.main() == 0
    assert calls[0] == (
        [module.sys.executable, str(module.ROOT / "scripts" / generator_name)],
        {"check": True},
    )
    assert calls[1][0][1] == str(module.ROOT / "scripts/push_kaggle_kernel.py")
    assert calls[1][1] == {"check": False}
    command = calls[1][0]
    assert "--offline" in command
    assert "--public" not in command
    assert command[command.index("--competition-source") + 1] == module.COMPETITION
    assert "--no-default-datasets" in command
    assert command[command.index("--machine-shape") + 1] == "NvidiaL4"
    assert command[command.index("--accelerator") + 1] == "NvidiaL4"
    assert command[command.index("--min-remaining-gpu-hours") + 1] == "50.0"
    for dataset in module.DATASETS:
        assert ["--dataset-source", dataset] == command[
            command.index(dataset) - 1 : command.index(dataset) + 1
        ]
    if script_name == "push_nvarc_opencode_kernel":
        assert command[command.index("--model-source") + 1] == module.NVARC_MODEL
        assert command[command.index("--kernel-source") + 1] == module.NVARC_UTILITY_KERNEL
        assert command[command.index("--docker-image") + 1] == module.NVARC_DOCKER_IMAGE
        assert command[command.index("--docker-image-pinning-type") + 1] == "original"
    else:
        assert "--no-default-models" in command
        assert command[command.index("--docker-image") + 1] == module.KAGGLE_DOCKER_IMAGE
        assert command[command.index("--docker-image-pinning-type") + 1] == "original"


def test_nvarc_push_can_preserve_exact_frozen_notebook(monkeypatch):
    module = _load_script("push_nvarc_opencode_kernel")
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: SimpleNamespace(
            source=module.DEFAULT_SOURCE,
            kernel_id="jcole75/test-kernel",
            title="test",
            timeout=60,
            min_remaining_gpu_hours=1.0,
            no_regenerate=True,
            public=False,
        ),
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    assert module.main() == 0
    assert len(calls) == 1
    assert calls[0][0][1] == str(module.ROOT / "scripts/push_kaggle_kernel.py")
    assert calls[0][1] == {"check": False}


@pytest.mark.parametrize(
    "script_name",
    [
        "push_nvarc_opencode_kernel",
        "push_opencode_qwen38_standalone_kernel",
    ],
)
def test_production_push_wrappers_reject_public_kernel(monkeypatch, script_name):
    module = _load_script(script_name)
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: SimpleNamespace(
            source=module.DEFAULT_SOURCE,
            kernel_id="jcole75/test-kernel",
            title="test",
            timeout=60,
            min_remaining_gpu_hours=50.0,
            public=True,
        ),
    )
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("public kernel must fail before subprocess"),
    )
    with pytest.raises(SystemExit, match="must remain private"):
        module.main()


def _verification_bundle(tmp_path: Path) -> tuple[Path, dict, dict]:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('exact')\n", "x = 1\n"],
            }
        ],
        "metadata": {"kaggle": {"accelerator": "nvidiaL4"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata = {
        "id": "jcole75/exact-kernel",
        "title": "Exact kernel",
        "code_file": "exact.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["owner/data-a", "owner/data-b"],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": ["owner/utility"],
        "model_sources": ["owner/model/framework/instance/1"],
        "machine_shape": "NvidiaL4",
        "docker_image": "registry/image@sha256:abc",
        "docker_image_pinning_type": "original",
    }
    (bundle / "exact.ipynb").write_text(json.dumps(notebook))
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata))
    return bundle, metadata, notebook


def test_remote_verifier_accepts_only_known_kaggle_serialization_variants(tmp_path):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)
    remote = dict(metadata)
    remote.update(
        {
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "false",
            "competition_sources": "arc-prize-2026-arc-agi-2",
            "kernel_sources": "owner/utility",
            "model_sources": "owner/model/framework/instance/1",
            "_pulled_notebook": {
                **notebook,
                "cells": [{**notebook["cells"][0], "source": "print('exact')\nx = 1\n"}],
            },
        }
    )
    assert module._verify_remote_kernel_bundle(bundle, remote, "nvidiaL4") == []


def test_remote_verifier_accepts_observed_kaggle_docker_serialization(tmp_path):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)

    # Kaggle's pulled metadata preserves the exact pinned digest but omits the
    # input-only pinning-type field.
    pinned_remote = {**metadata, "_pulled_notebook": notebook}
    pinned_remote.pop("docker_image_pinning_type")
    assert module._verify_remote_kernel_bundle(
        bundle, pinned_remote, "nvidiaL4"
    ) == []

    # When no Docker override is requested, Kaggle adds its selected base-image
    # digest to the pulled metadata.  It is not a user-requested contract field.
    local_metadata = json.loads((bundle / "kernel-metadata.json").read_text())
    local_metadata.pop("docker_image")
    local_metadata.pop("docker_image_pinning_type")
    (bundle / "kernel-metadata.json").write_text(json.dumps(local_metadata))
    default_remote = {
        **local_metadata,
        "docker_image": "registry/kaggle-default@sha256:def",
        "_pulled_notebook": notebook,
    }
    assert module._verify_remote_kernel_bundle(
        bundle, default_remote, "nvidiaL4"
    ) == []


def test_remote_verifier_accepts_cpu_none_shape_without_weakening_gpu_shape(tmp_path):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)
    metadata["enable_gpu"] = False
    metadata.pop("machine_shape")
    notebook["metadata"]["kaggle"].pop("accelerator")
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata))
    (bundle / "exact.ipynb").write_text(json.dumps(notebook))
    remote = {**metadata, "machine_shape": "None", "_pulled_notebook": notebook}
    assert module._verify_remote_kernel_bundle(bundle, remote, None) == []

    metadata["enable_gpu"] = True
    metadata["machine_shape"] = "NvidiaL4"
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata))
    assert any("machine_shape" in error for error in
               module._verify_remote_kernel_bundle(bundle, remote, None))


def test_remote_verifier_does_not_generalize_missing_original_pin_exception(
    tmp_path,
):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)
    metadata["docker_image_pinning_type"] = "latest"
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata))
    remote = {**metadata, "_pulled_notebook": notebook}
    remote.pop("docker_image_pinning_type")
    errors = module._verify_remote_kernel_bundle(bundle, remote, "nvidiaL4")
    assert any("docker_image_pinning_type" in error for error in errors)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("is_private", False),
        ("enable_internet", True),
        ("dataset_sources", ["owner/data-a"]),
        ("competition_sources", []),
        ("kernel_sources", []),
        ("model_sources", []),
        ("machine_shape", "NvidiaTeslaP100"),
        ("docker_image", "registry/other@sha256:def"),
        ("docker_image_pinning_type", "latest"),
    ],
)
def test_remote_verifier_fails_closed_on_metadata_drift(tmp_path, field, bad_value):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)
    remote = {**metadata, field: bad_value, "_pulled_notebook": notebook}
    assert module._verify_remote_kernel_bundle(bundle, remote, "nvidiaL4")


def test_remote_verifier_fails_closed_on_notebook_or_accelerator_drift(tmp_path):
    module = _load_script("push_kaggle_kernel")
    bundle, metadata, notebook = _verification_bundle(tmp_path)
    changed = json.loads(json.dumps(notebook))
    changed["cells"][0]["source"] = ["print('different')\n"]
    remote = {**metadata, "_pulled_notebook": changed}
    errors = module._verify_remote_kernel_bundle(bundle, remote, "nvidiaTeslaP100")
    assert any("notebook differs" in error for error in errors)
    assert any("notebook accelerator" in error for error in errors)


def test_push_main_fails_after_successful_cli_push_when_remote_verification_drifts(
    tmp_path, monkeypatch
):
    module = _load_script("push_kaggle_kernel")
    source = tmp_path / "source.ipynb"
    source.write_text("{}")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "kernel-metadata.json").write_text("{}")
    args = SimpleNamespace(
        source="source.ipynb",
        output_dir="dist",
        kernel_id="jcole75/exact-kernel",
        title="Exact kernel",
        competition_sources=["arc-prize-2026-arc-agi-2"],
        dataset_sources=[],
        kernel_sources=[],
        model_sources=[],
        no_default_models=True,
        machine_shape="NvidiaL4",
        docker_image=None,
        docker_image_pinning_type=None,
        no_default_datasets=True,
        cpu=False,
        tpu=False,
        offline=True,
        public=False,
        timeout=60,
        accelerator="NvidiaL4",
        min_remaining_gpu_hours=None,
    )
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setattr(module, "setup_kaggle_credentials", lambda: True)
    monkeypatch.setattr(module, "_ensure_kaggle_module_cli", lambda: True)
    monkeypatch.setattr(module, "_kernels_push_supports_accelerator", lambda: True)
    monkeypatch.setattr(module, "export_kernel_bundle", lambda **_kwargs: bundle)
    monkeypatch.setattr(
        module,
        "_run_kaggle",
        lambda *_args, **_kwargs: SimpleNamespace(stdout="push complete", stderr=""),
    )
    pulled = []

    def fake_pull(kernel_id):
        pulled.append(kernel_id)
        return {}, None

    monkeypatch.setattr(module, "_pull_remote_kernel_metadata", fake_pull)
    monkeypatch.setattr(
        module,
        "_verify_remote_kernel_bundle",
        lambda *_args, **_kwargs: ["pulled source drift"],
    )
    assert module.main() == 1
    assert pulled == ["jcole75/exact-kernel"]


def test_push_main_fails_before_export_when_gpu_quota_is_below_reserve(
    tmp_path, monkeypatch
):
    module = _load_script("push_kaggle_kernel")
    args = SimpleNamespace(min_remaining_gpu_hours=50.0)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setattr(module, "setup_kaggle_credentials", lambda: True)
    monkeypatch.setattr(module, "_ensure_kaggle_module_cli", lambda: True)
    monkeypatch.setattr(
        module,
        "_fetch_gpu_quota_snapshot",
        lambda: {
            "used_gpu_hours": 48.5,
            "reserved_gpu_hours": 0.0,
            "total_gpu_hours": 60.0,
            "remaining_unreserved_gpu_hours": 11.5,
            "refresh_at": "2026-08-29T00:00:00+00:00",
        },
    )
    monkeypatch.setattr(
        module,
        "export_kernel_bundle",
        lambda **_kwargs: pytest.fail("quota gate must run before export"),
    )
    assert module.main() == 1


def test_gpu_quota_snapshot_counts_running_reservations(monkeypatch):
    module = _load_script("push_kaggle_kernel")
    quota = SimpleNamespace(
        time_used=module.timedelta(hours=10),
        time_reserved=module.timedelta(hours=8),
        total_time_allowed=module.timedelta(hours=60),
    )
    response = SimpleNamespace(
        gpu_quota=quota,
        quota_refresh_time=None,
    )

    class FakeApi:
        def authenticate(self):
            return None

        def quota_view(self):
            return response

    kaggle_api = importlib.import_module("kaggle.api.kaggle_api_extended")

    monkeypatch.setattr(kaggle_api, "KaggleApi", FakeApi)
    snapshot = module._fetch_gpu_quota_snapshot()
    assert snapshot["remaining_unreserved_gpu_hours"] == 42.0
