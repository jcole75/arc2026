"""Static and CPU-only checks for the isolated Spark-X2.5 runtime bundle."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime/spark_x25_4b_20260902"
DOCKERFILE = RUNTIME / "Dockerfile"
CPU_SMOKE = RUNTIME / "spark_plugin_cpu_smoke.py"
BUILD = ROOT / "scripts/build_spark_x25_4b_vllm_plugin_image_20260902.sh"
LAUNCH = ROOT / "scripts/launch_spark_x25_4b_opencode_residual_gate_20260902.sh"
OPENCODE_SMOKE = ROOT / "scripts/run_spark_x25_4b_opencode_tool_smoke_20260902.py"
MODEL_MANIFEST = ROOT / "docs/experiments/spark_x25_4b_snapshot_manifest_20260902.json"
BUNDLE_MANIFEST = ROOT / "docs/experiments/spark_x25_4b_controlled_tool_smoke_bundle_20260902.json"

TESTED_VLLM_COMMIT = "81efe7883f30582696b69f9b9ea93c4819a8c608"
RUNTIME_VLLM_COMMIT = "2cf0a6915ce544dc493a0990f2ea38d81601128a"
PLUGIN_COMMIT = "3e1040e63a5907e4c748a485d6795d739dcd5bd6"


def test_bundle_files_exist() -> None:
    for path in (
        DOCKERFILE,
        CPU_SMOKE,
        BUILD,
        LAUNCH,
        OPENCODE_SMOKE,
        MODEL_MANIFEST,
        BUNDLE_MANIFEST,
    ):
        assert path.is_file(), path


def test_cpu_fixtures_are_valid_python() -> None:
    ast.parse(CPU_SMOKE.read_text(encoding="utf-8"), filename=str(CPU_SMOKE))
    ast.parse(OPENCODE_SMOKE.read_text(encoding="utf-8"), filename=str(OPENCODE_SMOKE))


def test_dockerfile_is_an_isolated_overlay() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM ${VLLM_BASE_IMAGE}" in text
    assert "COPY Spark-plugin /opt/spark-plugin" in text
    assert "--no-deps --no-build-isolation" in text
    assert "ENV VLLM_PLUGINS=spark2_5" in text
    assert "ENV SPARK2_5_PLUGIN_OVERRIDE=1" in text
    assert "FROM vllm/vllm-openai:v0.27.1" not in text


def test_build_script_binds_pinned_sources_without_remote_mutation() -> None:
    text = BUILD.read_text(encoding="utf-8")
    assert TESTED_VLLM_COMMIT in text
    assert PLUGIN_COMMIT in text
    assert "docker buildx build" in text
    assert "--no-deps" in DOCKERFILE.read_text(encoding="utf-8")
    assert "ssh " not in text
    assert "scp " not in text


def test_controlled_launcher_has_guard_and_rollback() -> None:
    text = LAUNCH.read_text(encoding="utf-8")
    assert 'SPARK_LAUNCH_CONFIRM:-}" == "I_UNDERSTAND_REMOTE_GPU"' in text
    assert 'SPARK_PORT:-18000}' in text
    assert '"$SPARK_PORT" == 18000' in text
    assert "--port \"$SPARK_PORT\"" in text
    assert "--network host" in text
    assert "--gpus \"device=$SPARK_GPU_DEVICE\"" in text
    assert "SERVER_RESTORED" in text
    assert "SPARK_TOOL_SMOKE_COMPLETE" in text
    assert "AUDIT_COMPLETE" in text
    assert 'cd -- "$root"' in text
    assert "find . -type f ! -name SHA256SUMS -print0" in text
    assert "sha256sum -c \"$sumfile\"" in text
    assert '"${DOCKER[@]}" stop' in text
    assert '"${DOCKER[@]}" start "$PRODUCTION_CONTAINER"' in text
    assert "docker rm -f" not in text
    assert "--signal=KILL" not in text
    assert TESTED_VLLM_COMMIT not in text or "tested" in text


def test_launcher_shell_syntax() -> None:
    completed = subprocess.run(
        ["bash", "-n", str(LAUNCH)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_build_script_shell_syntax() -> None:
    completed = subprocess.run(
        ["bash", "-n", str(BUILD)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_cpu_smoke_binds_parser_and_no_arc_labels() -> None:
    text = CPU_SMOKE.read_text(encoding="utf-8")
    assert 'EXPECTED_ARCHITECTURE = "Spark2_5ForCausalLM"' in text
    assert 'EXPECTED_PARSER = "spark25"' in text
    assert "write_file" in text and "read_file" in text
    assert "UNKNOWN_FIXTURE" in text
    assert "SPARK_PLUGIN_CPU_SMOKE_PASS=true" in text


def test_opencode_smoke_uses_real_runner_and_no_arc_inputs() -> None:
    text = OPENCODE_SMOKE.read_text(encoding="utf-8")
    assert 'EXPECTED_OPENCODE_VERSION = "1.18.23"' in text
    assert "run_opencode_agent" in text
    assert "sandbox_network_mode=\"isolated\"" in text
    assert '"arc_labels_or_hidden_outputs_supplied": False' in text
    assert '"name": "write"' in text and '"name": "read"' in text
    assert 'args.get("filePath")' in text
    assert "--expected-opencode-sha256" in text
    assert "arc-agi" not in text.lower()


def _load_opencode_smoke_module():
    spec = importlib.util.spec_from_file_location("spark_opencode_smoke", OPENCODE_SMOKE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_opencode_smoke_accepts_native_file_path_tool_arguments() -> None:
    module = _load_opencode_smoke_module()
    write = module.require_write_trace(
        [
            {
                "name": "write",
                "arguments": {
                    "filePath": "/workspace/solver.py",
                    "content": "def transform(grid):\n    return grid\n",
                },
            }
        ]
    )
    read = module.require_read_trace(
        [{"name": "read", "arguments": {"filePath": "/workspace/solver.py"}}]
    )
    assert write["name"] == "write"
    assert read == {"name": "read", "filePath": "/workspace/solver.py"}


def test_opencode_smoke_rejects_legacy_or_extra_tools() -> None:
    module = _load_opencode_smoke_module()
    with pytest.raises(SystemExit):
        module.require_write_trace(
            [
                {
                    "name": "write_file",
                    "arguments": {
                        "path": "/workspace/solver.py",
                        "content": "def transform(grid):\n    return grid\n",
                    },
                }
            ]
        )
    with pytest.raises(SystemExit):
        module.require_read_trace(
            [
                {"name": "read", "arguments": {"filePath": "/workspace/solver.py"}},
                {"name": "edit", "arguments": {}},
            ]
        )


def test_model_manifest_is_pinned_and_complete() -> None:
    payload = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    assert payload["repo_id"] == "XHToken/Spark-X2.5-4B"
    assert payload["revision"] == "1e4c2477f330d1f11304d0dc092a9dbf4075f470"
    if payload.get("total_bytes") is not None:
        assert payload["total_bytes"] == sum(int(row["size"]) for row in payload["files"])
    assert len(payload["files"]) == 23
    paths = [row["path"] for row in payload["files"]]
    assert len(paths) == len(set(paths))
    assert all(
        len(str(row.get("sha256") or row.get("lfs_sha256") or row.get("git_blob_sha1")))
        in {40, 64}
        for row in payload["files"]
    )
    assert "modeling_spark.py" in paths
    assert "chat_template.jinja" in paths


def test_bundle_manifest_records_unbound_operator_inputs() -> None:
    payload = json.loads(BUNDLE_MANIFEST.read_text(encoding="utf-8"))
    assert payload["status"] == "local_bundle_ready_unlaunched"
    assert payload["quality_claim"] is False
    assert payload["source_bindings"]["vllm_commit"] == RUNTIME_VLLM_COMMIT
    assert payload["source_bindings"]["spark_plugin_commit"] == PLUGIN_COMMIT
    required = payload["operator_bindings_required_before_launch"]
    assert required["status"] == "UNBOUND_REQUIRED_INPUTS"
    assert required["spark_image_id"] is None
    assert payload["smoke_contract"]["opencode_version"] == "1.18.23"
    assert payload["smoke_contract"]["required_tools"] == ["write", "read"]
    assert payload["smoke_contract"]["opencode_sha256"] is None
    assert payload["future_arc_gate"]["panel_sha256"] == (
        "75f766bab1d340583cd1801620b1b780b89463b6fa5b558ff3a9eba5f98bec91"
    )
