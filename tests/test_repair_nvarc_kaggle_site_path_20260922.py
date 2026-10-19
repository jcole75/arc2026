"""Guard the Kaggle-only compiled-package precedence repair."""

import ast
import hashlib
import json
from pathlib import Path
import posixpath
import subprocess
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_nvfp4_opencode_quickconclusion_l4_bounded_validation_20260922 as bounded  # noqa: E402
import verify_opencode_kaggle_bundle_20260922 as verifier  # noqa: E402


def test_nvarc_entrypoints_promote_compiled_site_packages_and_bind_hashes():
    notebook = bounded.build_notebook()
    repaired = []
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if "pip_install_unsloth_flash_patch" not in source:
            continue
        repaired.append(index)
        assert "sys.path[:] = _other + _sorokin" not in source
        assert "sys.path[:] = _site_first + [p for p in _other if p not in _site_first] + _sorokin" in source
        assert "p.replace('-', '_')" in source
    assert repaired == [2, 3, 7, 9, 12]
    rows = verifier.verify_written_runtime(notebook)
    assert {row["path"] for row in rows} == {
        "settings.py", "arc_loader.py", "arc_decoder.py", "arc_solver.py",
        "starter.py", "make_submission.py", "run_all.py",
    }


def test_nvarc_challenge_path_resolves_in_child_without_notebook_override():
    notebook = bounded.build_notebook()
    settings_source = "".join(notebook["cells"][3]["source"]).split("\n", 1)[1]
    function = next(
        node for node in ast.parse(settings_source).body
        if isinstance(node, ast.FunctionDef) and node.name == "challenges_path"
    )
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<settings>", "exec"), namespace)
    configured_root = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
    actual_root = "/kaggle/input/arc-prize-2026-arc-agi-2"
    for rerun, filename in (
        (False, "arc-agi_evaluation_challenges.json"),
        (True, "arc-agi_test_challenges.json"),
    ):
        actual_path = f"{actual_root}/{filename}"
        namespace.update(
            is_rerun=lambda rerun=rerun: rerun,
            TEST_CHALLENGES_PATH=f"{configured_root}/arc-agi_test_challenges.json",
            EVALUATION_CHALLENGES_PATH=f"{configured_root}/arc-agi_evaluation_challenges.json",
            os=SimpleNamespace(
                path=SimpleNamespace(
                    isfile=lambda path, target=actual_path: path == target,
                    basename=posixpath.basename,
                    join=posixpath.join,
                )
            ),
        )
        assert namespace["challenges_path"]() == actual_path


def test_opencode_handoff_has_executable_grid_validator():
    notebook = bounded.build_notebook()
    runtime = "".join(notebook["cells"][17]["source"])
    wanted = {"_valid_grid", "_valid_submission", "_read_bound_records"}
    functions = [
        node for node in ast.parse(runtime).body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in functions} == wanted
    namespace = {"hashlib": hashlib, "json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<handoff>", "exec"), namespace)
    valid_grid = namespace["_valid_grid"]
    assert valid_grid([[0]])
    assert valid_grid([[1, 2], [3, 9]])
    for bad in ([], [[1], [1, 2]], [[True]], [[10]], [[-1]], [[0] * 31]):
        assert not valid_grid(bad)
    challenges = {"task": {"test": [{"input": [[0]]}]}}
    submission = {"task": [{"attempt_1": [[0]], "attempt_2": [[3]]}]}
    assert namespace["_valid_submission"](submission, challenges)
    submission["task"][0]["attempt_1"] = [[True]]
    assert not namespace["_valid_submission"](submission, challenges)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "submission.json"
        records = path.with_name("records.json")
        records.write_text(json.dumps({
            "metadata": {"last_checkpoint_submission_sha256": "bound-sha"},
            "records": [],
        }))
        assert namespace["_read_bound_records"](path, "bound-sha")["metadata"]
        assert namespace["_read_bound_records"](path, "other-sha") is None


def test_opencode_publisher_accepts_a_bound_checkpoint():
    runtime = "".join(bounded.build_notebook()["cells"][17]["source"])
    wanted = {"_valid_grid", "_valid_submission", "_read_bound_records", "_mirror_submission"}
    functions = [
        node for node in ast.parse(runtime).body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in functions} == wanted
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        work = root / "work"
        work.mkdir()
        output = work / "candidate.json"
        payload = {"task": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}
        output.write_text(json.dumps(payload))
        submission_sha = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        output.with_name("records.json").write_text(json.dumps({
            "metadata": {
                "last_checkpoint_submission_sha256": submission_sha,
                "checkpoint_sequence": 1,
            },
            "records": [{"task_id": "task", "test_index": 0, "attempt_1": [[2]]}],
        }))
        state = {}
        namespace = {
            "hashlib": hashlib, "json": json, "Path": Path,
            "ROOT_SUBMISSION": root / "submission.json", "WORK": work, "STATE": state,
            "_atomic_submission": lambda value, challenges: (root / "submission.json").write_text(
                json.dumps(value)
            ),
            "_observe_submission": lambda value, path: None,
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), "<publisher>", "exec"), namespace)
        assert namespace["_mirror_submission"](output, {"task": {"test": [{}]}})
        assert state["published_runner_checkpoint"]["committed_attempt_count"] == 1


def test_solver_bundle_wins_after_notebook_cached_src_package():
    runtime = "".join(bounded.build_notebook()["cells"][17]["source"])
    function = next(
        node for node in ast.parse(runtime).body
        if isinstance(node, ast.FunctionDef) and node.name == "_activate_solver_package"
    )
    assert "_activate_solver_package(bundle)" in runtime
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "src/modules").mkdir(parents=True)
        bundle = root / "bundle"
        (bundle / "src/modules").mkdir(parents=True)
        (bundle / "scripts").mkdir()
        (bundle / "src/__init__.py").touch()
        (bundle / "src/modules/__init__.py").touch()
        (bundle / "src/modules/opencode_arc_runner.py").write_text("MARKER = 1\n")
        program = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            f"root, bundle = Path({str(root)!r}), Path({str(bundle)!r})\n"
            "sys.path.insert(0, str(root))\n"
            "import src.modules\n"
            "assert importlib.util.find_spec('src.modules.opencode_arc_runner') is None\n"
            + ast.unparse(function) + "\n"
            "_activate_solver_package(bundle)\n"
            "spec = importlib.util.find_spec('src.modules.opencode_arc_runner')\n"
            "assert spec is not None and str(bundle) in spec.origin\n"
        )
        child = subprocess.run(
            [sys.executable, "-I", "-c", program],
            capture_output=True, text=True, timeout=20, check=False,
        )
        assert child.returncode == 0, child.stderr
