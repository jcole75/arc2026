"""The public-facing notebook cells reproduce the frozen solver source exactly."""

from __future__ import annotations

import ast
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_readable_opencode_l4_notebooks_20260922 as builder
import verify_readable_opencode_l4_notebook_20260922 as verifier


def _literal(source: str, name: str):
    return ast.literal_eval(builder.assignment(ast.parse(source), name).value)


@pytest.mark.parametrize("kind", ["opencode", "ensemble"])
def test_readable_source_is_exact_and_runtime_has_no_archive(kind: str, tmp_path: Path) -> None:
    spec = builder.SPECS[kind]
    notebook, details = builder.readable_notebook(kind)
    source_notebook = json.loads((builder.NOTEBOOKS / spec["source"]).read_text())
    old_runtime = builder.source(source_notebook["cells"][spec["runtime_cell"]])
    _, frozen_files = builder.decode_bundle(old_runtime)
    expected_files = builder.select_files(frozen_files)
    if kind == "ensemble":
        expected_files.pop("scripts/capture_openai_http_traffic.py")
        builder.patch_ensemble_slot_report(expected_files)
    if kind == "opencode":
        expected_files.pop("COMMANDS.json")
        expected_files.pop("scripts/capture_openai_http_traffic.py")
        builder.patch_standalone_rescue_budget(expected_files)
        worker = ast.literal_eval(
            builder.assignment(ast.parse(old_runtime), "PUBLIC_SCORE_WORKER_SOURCE").value
        )
        scorer_cell = next(builder.source(cell) for cell in notebook["cells"]
                           if builder.source(cell).startswith("PUBLIC_SCORE_WORKER_SOURCE = r'''"))
        assert _literal(scorer_cell, "PUBLIC_SCORE_WORKER_SOURCE") == worker

    settings = next(builder.source(cell) for cell in notebook["cells"]
                    if "SETTINGS = {" in builder.source(cell))
    manifest_source = next(builder.source(cell) for cell in notebook["cells"]
                           if "INLINE_SOURCE_SHA256 = {" in builder.source(cell))
    actual_settings = _literal(settings, "SETTINGS")
    actual_manifest = _literal(manifest_source, "INLINE_SOURCE_SHA256")
    assert actual_settings["runtime_dataset"] == builder.RUNTIME_DATASET
    assert set(actual_manifest) == set(expected_files)
    assert details["source_files"] == len(expected_files)

    if kind == "opencode":
        runner = expected_files["scripts/run_nvarc_opencode_fallback.py"].decode()
        function = next(node for node in ast.parse(runner).body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "_bounded_worker_args")
        source = ast.get_source_segment(runner, function)
        assert "rescue_reserve = min(configured_rescue, effective_budget / 4.0)" in source

    written = {}
    for cell in notebook["cells"]:
        content = builder.source(cell)
        if content.startswith("%%writefile ") and "/bundle/" in content.splitlines()[0]:
            heading, body = content.split("\n", 1)
            relative = heading.split("/bundle/", 1)[1]
            written[relative] = body.encode()
    assert written == {name: value for name, value in expected_files.items()
                       if name.endswith(".py") and value}
    for name, payload in expected_files.items():
        assert actual_manifest[name] == hashlib.sha256(payload).hexdigest()
        if name.endswith(".py"):
            compile(payload, name, "exec")

    runtime = builder.source(notebook["cells"][-1])
    assert "BUNDLE_B64" not in runtime
    assert "base64.b64decode" not in runtime
    assert "def unpack_embedded_bundle():" in runtime
    assert "main()" in runtime
    if kind == "opencode":
        assert '"-I", "-c", PUBLIC_SCORE_WORKER_SOURCE' in runtime
        assert "scripts/opencode_public_score_worker.py" not in actual_manifest
        assert "capture_openai_http_traffic.py" not in runtime
        assert "start_capture_proxy" not in runtime
    compile(runtime, "<readable notebook runtime>", "exec")
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False

    # Execute the actual preflight function against transplanted source files.
    root = tmp_path / actual_settings["run_id"] / "bundle"
    for name, payload in expected_files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    tree = ast.parse(runtime)
    check = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "unpack_embedded_bundle")
    check_source = ast.get_source_segment(runtime, check)
    scope = {
        "Path": Path, "SETTINGS": actual_settings, "INLINE_ROOT": root,
        "INLINE_SOURCE_SHA256": actual_manifest, "STATE": {},
        "digest": lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
        "hashlib": hashlib, "json": json,
    }
    exec(compile(check_source, "<inline preflight>", "exec"), scope)
    assert scope["unpack_embedded_bundle"]() == root
    actual_settings["run_id"] = "renamed_output_directory"
    assert scope["unpack_embedded_bundle"]() == root
    damaged = root / "scripts/run_nvarc_opencode_fallback.py"
    damaged.write_bytes(damaged.read_bytes() + b"# changed\n")
    with pytest.raises(RuntimeError, match="inline source mismatch"):
        scope["unpack_embedded_bundle"]()


def test_nvarc_primary_clock_and_readable_module_order() -> None:
    notebook, _ = builder.readable_notebook("ensemble")
    cells = [builder.source(cell) for cell in notebook["cells"]]
    assert any("Shared Kaggle deadline started before primary setup" in cell for cell in cells)
    assert any(cell.startswith("%%writefile settings.py\n") for cell in cells)
    module = next(i for i, value in enumerate(cells)
                  if value.startswith("%%writefile ")
                  and value.splitlines()[0].endswith("/src/modules/nvarc_opencode_ensemble.py"))
    primary_receipt = next(i for i, value in enumerate(cells)
                           if "nvarc_primary_process_receipt.json" in value
                           and "_patch_run_all_for_starter_receipt" in value)
    merge = next(i for i, value in enumerate(cells)
                 if value.startswith("import settings as CFG\n\nif (CFG.is_rerun() or CFG.PUBLIC_VALIDATION):")
                 and "from src.modules.nvarc_opencode_ensemble import (" in value)
    assert primary_receipt < module < merge
    assert cells[merge - 1].startswith("import sys\nsys.path.insert(0, str(INLINE_ROOT))")


def test_standalone_late_task_keeps_rescue_inside_shared_deadline() -> None:
    notebook, _ = builder.readable_notebook("opencode")
    runner_cell = next(
        builder.source(cell) for cell in notebook["cells"]
        if builder.source(cell).startswith("%%writefile ")
        and builder.source(cell).splitlines()[0].endswith(
            "/scripts/run_nvarc_opencode_fallback.py"
        )
    )
    runner = runner_cell.split("\n", 1)[1]
    function = next(
        node for node in ast.parse(runner).body
        if isinstance(node, ast.FunctionDef) and node.name == "_bounded_worker_args"
    )
    namespace = {"argparse": argparse, "copy": copy, "math": math, "time": time}
    exec(ast.get_source_segment(runner, function), namespace)
    worker = namespace["_bounded_worker_args"](
        argparse.Namespace(
            stage_timeout=4200.0,
            no_write_rescue_timeout=600.0,
            stop_at_unix=time.time() + 3000.0,
            task_budget_seconds=0.0,
        ),
        "http://127.0.0.1:8042",
    )
    assert 2300.0 < worker.stage_timeout < 2500.0
    assert worker.no_write_rescue_timeout == 600.0
    assert worker.stage_timeout + worker.no_write_rescue_timeout <= (
        worker.scheduler_remaining_seconds_at_dispatch + 1e-6
    )


def test_nvarc_hash_gate_accepts_actual_kaggle_writefile_bytes() -> None:
    notebook, _ = builder.readable_notebook("ensemble")
    cells = [builder.source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    rows = verifier._verify_kaggle_nvarc_writefile(cells)
    assert len(rows) == 7
    settings_cell = next(value for value in cells if value.startswith("%%writefile settings.py\n"))
    settings_bytes = settings_cell.split("\n", 1)[1].encode()
    assert next(row["kaggle_written_sha256"] for row in rows if row["path"] == "settings.py") == (
        hashlib.sha256(settings_bytes if settings_bytes.endswith(b"\n") else settings_bytes + b"\n").hexdigest()
    )


def test_standalone_runner_command_matches_frozen_launcher(tmp_path: Path) -> None:
    spec = builder.SPECS["opencode"]
    original = json.loads((builder.NOTEBOOKS / spec["source"]).read_text())
    old_runtime = builder.source(original["cells"][spec["runtime_cell"]])
    _metadata, frozen_files = builder.decode_bundle(old_runtime)
    notebook, _ = builder.readable_notebook("opencode")
    new_runtime = builder.source(notebook["cells"][-1])
    settings = _literal(next(builder.source(cell) for cell in notebook["cells"]
                             if "SETTINGS = {" in builder.source(cell)), "SETTINGS")
    assert "COMMANDS.json" not in _literal(next(builder.source(cell) for cell in notebook["cells"]
                                             if "INLINE_SOURCE_SHA256 = {" in builder.source(cell)),
                                          "INLINE_SOURCE_SHA256")

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "COMMANDS.json").write_bytes(frozen_files["COMMANDS.json"])
    scope = {
        "Path": Path, "sys": sys, "json": json, "SETTINGS": settings,
        "STATE": {"bundle": {"path": str(bundle)}, "runtime": {"binaries": {
            "opencode": "/opt/opencode", "bwrap": "/usr/bin/bwrap", "proot": "/usr/bin/proot",
        }}},
        "MODEL_ID": "test-model", "SERVER_PORT": 8042, "STARTED": 1_000.0,
        "MAX_SECONDS": 3_600.0, "ARCHIVE_RESERVE": 120.0,
        "now": lambda: 1_100.0,
        "publication_deadline": lambda *args: 2_000.0,
    }
    commands = []
    for runtime in (old_runtime, new_runtime):
        tree = ast.parse(runtime)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "runner_command")
        local_scope = dict(scope)
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<runner command>", "exec"), local_scope)
        commands.append(local_scope["runner_command"](
            tmp_path / "challenges.json", tmp_path / "baseline.json", tmp_path / "output",
            ["fixture"], 4, 600,
        ))
    endpoint = commands[0].index("--base-url") + 1
    assert commands[0][endpoint] == "http://127.0.0.1:8043"
    assert commands[1][endpoint] == "http://127.0.0.1:8042"
    commands[0][endpoint] = commands[1][endpoint]
    assert commands[1] == commands[0]
    assert not any("/lambda/nfs/" in item for item in commands[1])
