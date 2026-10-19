"""CPU checks for the label-free KGMon-routing ARCsmith notebook.

These checks exercise the notebook builder and inspect the generated embedded
bundle.  They deliberately do not start a model, call Kaggle, or use ARC test
labels.  A routing change is useful only if the visible/public shortcut and
the hidden rerun recipe remain distinct, the immutable NVARC files remain
unchanged, and the worker scheduler actually receives the KGMon order.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_arcsmith_kgmon_targeting_20260927 as builder  # noqa: E402
from repair_arcsmith_nvarc_runtime_20260925 import source, writefiles  # noqa: E402


CANDIDATE = ROOT / "notebooks" / "arc2026-nvarc-arcsmith-kgmon25-20260927.ipynb"
BASE = ROOT / "work" / "arcsmith_score625_audit_20260925" / "inference_repl_repair_20260926" / "uploaded_source.ipynb"
BASE_SHA = builder.BASE_SHA

# These are the NVARC/runtime files copied from v13.  The candidate changes
# only the routing module, frozen runner, and the new admissions helper.
UNCHANGED_NVARC_FILES = (
    "runtime_compat.py",
    "settings.py",
    "arc_loader.py",
    "arc_decoder.py",
    "arc_solver.py",
    "starter.py",
    "make_submission.py",
    "run_all.py",
)


@pytest.fixture(scope="module")
def notebook():
    """Regenerate from the immutable source so checks cover current logic."""
    if not CANDIDATE.is_file():
        pytest.skip("KGMon candidate has not been generated")
    saved = json.loads(CANDIDATE.read_text())
    assert saved["metadata"]["arcsmith_kgmon_targeting"]["base_notebook_sha256"] == BASE_SHA
    generated = builder.build()
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    return generated


def _base_notebook():
    return json.loads(BASE.read_text())


def _files(nb):
    return writefiles(nb)


def _suffix_file(files, suffix):
    matches = [(key, value) for key, value in files.items() if key.endswith(suffix)]
    assert len(matches) == 1, f"expected one embedded {suffix}, got {len(matches)}"
    return matches[0]


def _assignment(text, name):
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing assignment {name}")


def _settings_source(nb):
    return _files(nb)["settings.py"]


def _load_settings(text, monkeypatch, mode):
    for key in (
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_INLINE_PUBLIC_VALIDATION",
        "ARC_INLINE_PRIMARY_TASK_IDS",
        "ARC_INLINE_PRIMARY_STOP",
        "ARC_INLINE_CHALLENGES",
    ):
        monkeypatch.delenv(key, raising=False)
    if mode == "public":
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "false")
        monkeypatch.setenv("ARC_INLINE_PUBLIC_VALIDATION", "1")
        monkeypatch.setenv(
            "ARC_INLINE_PRIMARY_TASK_IDS",
            '["0934a4d8", "36a08778", "981571dc"]',
        )
        monkeypatch.setenv("ARC_INLINE_PRIMARY_STOP", "9999999999")
        monkeypatch.setenv("ARC_INLINE_CHALLENGES", "/tmp/public-challenges.json")
    elif mode == "hidden-stale-public":
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
        # Competition mode must ignore visible-run leftovers.
        monkeypatch.setenv("ARC_INLINE_PUBLIC_VALIDATION", "1")
        monkeypatch.setenv("ARC_INLINE_PRIMARY_TASK_IDS", '["stale-public"]')
        monkeypatch.setenv("ARC_INLINE_PRIMARY_STOP", "1")
        monkeypatch.setenv("ARC_INLINE_CHALLENGES", "/tmp/stale-public.json")
    elif mode != "ordinary":
        raise ValueError(mode)

    fake_runtime = ModuleType("runtime_compat")
    monkeypatch.setitem(sys.modules, "runtime_compat", fake_runtime)
    namespace = {"__name__": "settings"}
    exec(compile(text, "settings.py", "exec"), namespace)
    return namespace


def _counts(settings):
    return (
        settings["TRAIN_AUG_PERMUTE_N"],
        settings["TRAIN_AUG_EXACT_COUNT"],
        settings["train_aug_count"](),
        settings["INFERENCE_AUG_PERMUTE_N"],
        settings["INFERENCE_AUG_EXACT_COUNT"],
        settings["inference_aug_count"](),
        settings["RESCORE_AUG_PERMUTE_N"],
        settings["RESCORE_AUG_EXACT_COUNT"],
        settings["rescore_aug_count"](),
    )


def _gate_values(nb, settings, public):
    gate = next(
        source(cell)
        for cell in nb["cells"]
        if "expected_primary_settings = " in source(cell)
    )
    tree = ast.parse(gate)
    cfg_values = {key: value for key, value in settings.items() if not key.startswith("__")}
    cfg = SimpleNamespace(**cfg_values)
    cfg.PUBLIC_VALIDATION = public
    execution = {"CFG": cfg}
    for node in tree.body:
        target_assignment = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in {"resolved_primary_settings", "expected_primary_settings"}
            for target in node.targets
        )
        updates_expected = isinstance(node, ast.If) and any(
            isinstance(child, ast.Name) and child.id == "expected_primary_settings"
            for child in ast.walk(node)
        )
        if target_assignment or updates_expected:
            module = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(module)
            exec(compile(module, "settings-gate", "exec"), execution)
    return execution["resolved_primary_settings"], execution["expected_primary_settings"]


def _manifest(nb):
    for cell in nb["cells"]:
        text = source(cell)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "INLINE_SOURCE_SHA256"
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise AssertionError("INLINE_SOURCE_SHA256 manifest is missing")


def test_candidate_is_current_builder_output_and_manifest_is_bound(notebook):
    files = _files(notebook)
    manifest = _manifest(notebook)
    helper_key, helper = _suffix_file(files, "scripts/arcsmith_kgmon_admission_20260927.py")
    assert helper_key.split("/bundle/", 1)[1] == "scripts/arcsmith_kgmon_admission_20260927.py"
    assert hashlib.sha256(helper.encode()).hexdigest() == manifest["scripts/arcsmith_kgmon_admission_20260927.py"]
    base_manifest = _manifest(_base_notebook())
    for relative, digest in manifest.items():
        key = next((candidate for candidate in files if candidate.endswith("/bundle/" + relative)), None)
        if key is None:
            # v13 carries a few package metadata hashes (for example
            # src/__init__.py) without a corresponding writefile cell.  Such
            # entries must remain the immutable base value; every newly added
            # routing file must be physically embedded and checked above.
            assert relative in base_manifest and base_manifest[relative] == digest, relative
        else:
            assert hashlib.sha256(files[key].encode()).hexdigest() == digest, relative
    assert notebook["metadata"]["arcsmith_kgmon_targeting"] == {
        "base_notebook_sha256": BASE_SHA,
        "fraction": 0.25,
        "selection_unit": "test item with two retained answers and finite top-answer KGMon score",
        "merge_policy": "replace only attempt2 on a verified answer different from both originals",
        "gpu_validated": False,
        "uploaded": False,
    }


def test_only_routing_bundle_files_differ_from_immutable_nvarc(notebook):
    base_files = _files(_base_notebook())
    candidate_files = _files(notebook)
    for name in UNCHANGED_NVARC_FILES:
        assert candidate_files[name] == base_files[name], name
    module_key, module = _suffix_file(candidate_files, "src/modules/nvarc_opencode_ensemble.py")
    runner_key, runner = _suffix_file(candidate_files, "scripts/run_nvarc_opencode_fallback.py")
    assert module_key.split("/bundle/", 1)[1] == "src/modules/nvarc_opencode_ensemble.py"
    assert runner_key.split("/bundle/", 1)[1] == "scripts/run_nvarc_opencode_fallback.py"
    assert "merge_nvarc_with_opencode" in module
    assert "policy == \"kgmon\"" in runner


@pytest.mark.parametrize("mode,public,expected", [
    ("public", True, (1, None, 8, 2, 2, 2, 1, 2, 2)),
    ("hidden-stale-public", False, (4, None, 32, 2, None, 16, 1, None, 8)),
    ("ordinary", False, (4, None, 32, 2, None, 16, 1, None, 8)),
])
def test_public_shortcut_hidden_recipe_and_gate_agree(notebook, monkeypatch, mode, public, expected):
    settings = _load_settings(_settings_source(notebook), monkeypatch, mode)
    assert settings["PUBLIC_VALIDATION"] is public
    assert _counts(settings) == expected
    resolved, expected_settings = _gate_values(notebook, settings, public)
    assert resolved == expected_settings
    assert expected_settings["TRAIN_AUG_COUNT"] == expected[2]
    assert expected_settings["INFERENCE_AUG_COUNT"] == expected[5]
    assert expected_settings["RESCORE_AUG_COUNT"] == expected[8]
    if public:
        assert settings["EVAL_ONLY_KEYS"] == ["0934a4d8", "36a08778", "981571dc"]
    else:
        assert settings["EVAL_ONLY_KEYS"] != ["stale-public"]


def test_kgmon_admission_and_handoff_are_label_free(notebook):
    files = _files(notebook)
    _, helper = _suffix_file(files, "scripts/arcsmith_kgmon_admission_20260927.py")
    challenge_inputs = ast.get_source_segment(
        helper,
        next(node for node in ast.walk(ast.parse(helper))
             if isinstance(node, ast.FunctionDef) and node.name == "_challenge_inputs"),
    )
    constants = {
        node.value
        for node in ast.walk(ast.parse(challenge_inputs))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert {"output", "solution", "label"}.isdisjoint(constants)
    handoff = next(
        source(cell)
        for cell in notebook["cells"]
        if "prepare_kgmon_admission(" in source(cell)
        and not source(cell).startswith("%%writefile ")
    )
    call = next(node for node in ast.walk(ast.parse(handoff))
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "prepare_kgmon_admission")
    assert [keyword.arg for keyword in call.keywords] == ["fraction"]
    assert [ast.unparse(arg) for arg in call.args[:5]] == [
        "nvarc", "challenges", "slots", "decoder.decoded_results", "getter_kgmon"
    ]
    admission_start = handoff.find("prepare_kgmon_admission")
    admission_window = handoff[admission_start - 1200:admission_start + 1800]
    assert "solutions_path" not in admission_window
    assert '"labels_used_for_selection": False' in helper
    assert '"label_free": True' in helper


def test_frozen_runner_selects_low_scores_then_holes_and_keeps_16_workers(notebook):
    files = _files(notebook)
    _, runner = _suffix_file(files, "scripts/run_nvarc_opencode_fallback.py")
    tree = ast.parse(runner)
    order_node = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == "order_jobs")
    namespace = {}
    exec("from __future__ import annotations\n" + ast.get_source_segment(runner, order_node), namespace)
    jobs = [
        {"task_id": "hole", "task_order": 3, "kgmon_score": None},
        {"task_id": "high", "task_order": 0, "kgmon_score": 0.8},
        {"task_id": "low2", "task_order": 2, "kgmon_score": 0.2},
        {"task_id": "low1", "task_order": 1, "kgmon_score": 0.1},
        {"task_id": "tie-b", "task_order": 5, "kgmon_score": 0.2},
        {"task_id": "tie-a", "task_order": 4, "kgmon_score": 0.2},
    ]
    ordered = namespace["order_jobs"](copy.deepcopy(jobs), {}, policy="kgmon")
    assert [job["task_id"] for job in ordered] == ["low1", "low2", "tie-a", "tie-b", "high", "hole"]
    assert 'choices=("challenge", "visible-sjf", "explicit", "kgmon"),' in runner
    assert "--job-order" in next(source(cell) for cell in notebook["cells"] if "def runner_command(" in source(cell))
    settings_cell = next(
        source(cell) for cell in notebook["cells"]
        if source(cell).startswith("# Edit these values")
    )
    settings = _assignment(settings_cell, "SETTINGS")
    assert settings["concurrency"] == 16
    assert settings["arcsmith_job_order"] == "kgmon"


def _load_embedded_ensemble(notebook):
    """Load the module text embedded in the generated notebook."""
    files = _files(notebook)
    _, text = _suffix_file(files, "src/modules/nvarc_opencode_ensemble.py")
    name = "_arcsmith_kgmon_embedded_ensemble"
    spec = importlib.util.spec_from_loader(name, loader=None)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(text, "embedded/nvarc_opencode_ensemble.py", "exec"), module.__dict__)
    return module


def _load_embedded_retention_guard(notebook):
    runtime = next(source(cell) for cell in notebook["cells"] if "def _retained_primary_slots" in source(cell))
    node = next(
        node for node in ast.walk(ast.parse(runtime))
        if isinstance(node, ast.FunctionDef) and node.name == "_retained_primary_slots"
    )
    namespace = {"__name__": "embedded_runtime_guard", "json": json, "Path": Path}
    exec(
        "from __future__ import annotations\n" + ast.get_source_segment(runtime, node),
        namespace,
    )
    return namespace["_retained_primary_slots"]


def _retention_fixture(module):
    challenges = {
        "task": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        }
    }
    primary = {"task": [{"attempt_1": [[7]], "attempt_2": [[8]]}]}
    slots = module.classify_nvarc_slots(
        primary, challenges, preserve_all_valid_candidates=True
    )
    row = slots["task"][0]
    row["replaceable"] = ["attempt_2"]
    row["kgmon_admission"] = {
        "metric": "score_kgmon",
        "top1_score": 0.1,
        "top1_grid": [[7]],
    }
    return challenges, primary, slots


def _verified_record(grid, **extra):
    return {
        "task_id": "task",
        "test_index": 0,
        "code_candidate_final": grid,
        "attempt_1_source": "final_code",
        "source_written": True,
        "training_ok_final": True,
        "status": "completed",
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
        **extra,
    }


def _run_embedded_guard(notebook, monkeypatch, tmp_path, candidate, records):
    module = _load_embedded_ensemble(notebook)
    guard = _load_embedded_retention_guard(notebook)
    challenges, _primary, _slots = _retention_fixture(module)
    challenge_path = tmp_path / "challenges.json"
    challenge_path.write_text(json.dumps(challenges) + "\n")
    records_path = tmp_path / "competition" / "records.json"
    records_path.parent.mkdir()
    records_path.write_text(json.dumps({"records": records}) + "\n")
    monkeypatch.setitem(sys.modules, "src.modules.nvarc_opencode_ensemble", module)
    namespace = guard.__globals__
    namespace.update(
        _load_challenges=lambda _path: challenges,
        _competition_file=lambda _hidden: challenge_path,
        HIDDEN_RERUN=False,
        WORK=tmp_path,
    )
    return guard


def test_embedded_retention_guard_accepts_only_verified_novel_attempt2(
    notebook, monkeypatch, tmp_path
):
    module = _load_embedded_ensemble(notebook)
    _challenges, primary, slots = _retention_fixture(module)
    candidate = copy.deepcopy(primary)
    candidate["task"][0]["attempt_2"] = [[5]]
    guard = _run_embedded_guard(
        notebook,
        monkeypatch,
        tmp_path,
        candidate,
        [_verified_record([[5]])],
    )
    assert guard(primary, candidate, {"slots": slots}) == 1


def test_embedded_retention_guard_rejects_attempt1_mutation(notebook, monkeypatch, tmp_path):
    module = _load_embedded_ensemble(notebook)
    _challenges, primary, slots = _retention_fixture(module)
    candidate = copy.deepcopy(primary)
    candidate["task"][0]["attempt_1"] = [[9]]
    guard = _run_embedded_guard(notebook, monkeypatch, tmp_path, candidate, [])
    with pytest.raises(RuntimeError, match="retained NVARC slot"):
        guard(primary, candidate, {"slots": slots})


@pytest.mark.parametrize(
    "records",
    [
        [],
        [_verified_record([[7]])],  # duplicate of baseline attempt_1
        [_verified_record([[8]])],  # duplicate of baseline attempt_2
        [_verified_record([[5]], training_ok_final=False)],
        [_verified_record([[5]], source_written=False)],
        [_verified_record([[5]], audit={"protocol_clean": False})],
    ],
)
def test_embedded_retention_guard_rejects_unauthorized_attempt2(
    notebook, monkeypatch, tmp_path, records
):
    module = _load_embedded_ensemble(notebook)
    _challenges, primary, slots = _retention_fixture(module)
    candidate = copy.deepcopy(primary)
    candidate["task"][0]["attempt_2"] = [[5]]
    guard = _run_embedded_guard(notebook, monkeypatch, tmp_path, candidate, records)
    with pytest.raises(RuntimeError, match="no matching verified ARCsmith record"):
        guard(primary, candidate, {"slots": slots})
