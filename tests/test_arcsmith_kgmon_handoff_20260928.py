"""Execute frozen and repaired notebook handoff cells without models or Kaggle."""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_arcsmith_kgmon_gpu_validation_20260927 as gpu_builder  # noqa: E402
import create_arcsmith_kgmon_targeting_20260927 as targeting_builder  # noqa: E402
from repair_arcsmith_nvarc_runtime_20260925 import source  # noqa: E402


@lru_cache(maxsize=4)
def _notebook(recipe):
    if recipe == "targeting":
        return targeting_builder.build()
    if recipe == "gpu":
        return gpu_builder.build()
    path = ROOT / "work/arcsmith_kgmon_routing_20260927/gpu_validation"
    return json.loads((path / f"renamed_exact_{recipe}_source.ipynb").read_text())


def _embedded_ensemble(notebook, monkeypatch):
    text = next(source(c).split("\n", 1)[1] for c in notebook["cells"]
                if source(c).startswith("%%writefile ")
                and source(c).splitlines()[0].endswith("/nvarc_opencode_ensemble.py"))
    name = "src.modules.nvarc_opencode_ensemble"
    module = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(text, "frozen/nvarc_opencode_ensemble.py", "exec"), module.__dict__)
    return module


def _fixture(module):
    """Keep selected-only, missing-only, mixed and unselected parents distinct."""
    challenges = {
        task: {"train": [{"input": [[1]], "output": [[2]]}],
               "test": [{"input": [[3]]} for _ in range(count)]}
        for task, count in (("selected", 1), ("missing", 1), ("mixed", 2), ("control", 1))
    }
    primary = {
        "selected": [{"attempt_1": [[7]], "attempt_2": [[8]]}],
        "missing": [{"attempt_1": [[9]], "attempt_2": [[0]]}],
        "mixed": [{"attempt_1": [[1]], "attempt_2": [[2]]},
                  {"attempt_1": [[3]], "attempt_2": [[0]]}],
        "control": [{"attempt_1": [[4]], "attempt_2": [[5]]}],
    }
    slots = module.classify_nvarc_slots(primary, challenges, preserve_all_valid_candidates=True)
    for task, score in (("selected", -9.0), ("mixed", -8.0)):
        slots[task][0].update(
            replaceable=["attempt_2"],
            kgmon_admission={"metric": "score_kgmon", "top1_score": score,
                             "top1_grid": copy.deepcopy(primary[task][0]["attempt_1"])},
        )
    jobs = module.build_opencode_jobs(slots, challenges, baseline_submission=primary)
    assert {j["task_id"] for j in jobs} == {"selected", "missing", "mixed"}
    assert next(j for j in jobs if j["task_id"] == "mixed")["all_test_indices"] == [0, 1]
    return challenges, primary, slots, jobs


def _execute_guard(notebook, fixture, tmp_path, monkeypatch, *, hidden):
    """Run the entire real cell against receipts and files in a remapped work dir."""
    challenges, primary, slots, jobs = fixture
    tmp_path.mkdir(parents=True, exist_ok=True)
    primary_bytes = (json.dumps(primary, separators=(",", ":")) + "\n").encode()
    for name in ("submission.json", "nvarc_submission.json"):
        (tmp_path / name).write_bytes(primary_bytes)
    files = {
        "challenges.json": challenges,
        "nvarc_slot_report.json": {"slots": slots},
        "opencode_fallback_plan.json": {"jobs": jobs},
        "nvarc_primary_process_receipt.json": {
            "status": "success", "process_returncode": 0, "starter_returncode": 0,
            "usable_nonzero_grid_count": 1,
            "submission_sha256": hashlib.sha256(primary_bytes).hexdigest(),
        },
    }
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value) + "\n")
    settings = ModuleType("settings")
    settings.is_rerun = lambda: hidden
    settings.PUBLIC_VALIDATION = not hidden
    settings.challenges_path = lambda: str(tmp_path / "challenges.json")
    monkeypatch.setitem(sys.modules, "settings", settings)
    text = next(source(c) for c in notebook["cells"]
                if "Strict NVARC handoff validated:" in source(c))
    assert text.count('Path("/kaggle/working")') == 1
    text = text.replace('Path("/kaggle/working")', "Path(working_root)")
    exec(compile(text, "strict_handoff_cell.py", "exec"), {"working_root": tmp_path})
    assert (tmp_path / "submission.json").read_bytes() == primary_bytes


@pytest.mark.parametrize("recipe", ["v15", "v16"])
@pytest.mark.parametrize("hidden", [True, False], ids=["hidden", "public"])
def test_submitted_notebook_reproduces_selected_only_handoff_failure(recipe, hidden, tmp_path, monkeypatch):
    nb = _notebook(recipe)
    fixture = _fixture(_embedded_ensemble(nb, monkeypatch))
    with pytest.raises(RuntimeError, match="OpenCode jobs do not exactly match tasks with NVARC holes"):
        _execute_guard(nb, fixture, tmp_path, monkeypatch, hidden=hidden)


@pytest.mark.parametrize("recipe", ["targeting", "gpu"])
@pytest.mark.parametrize("hidden", [True, False], ids=["hidden", "public"])
@pytest.mark.parametrize("alias", [False, True], ids=["canonical", "compatibility-alias"])
def test_generated_handoff_accepts_selected_missing_and_mixed_jobs(recipe, hidden, alias, tmp_path, monkeypatch):
    nb = _notebook(recipe)
    module = _embedded_ensemble(nb, monkeypatch)
    challenges, primary, slots, jobs = _fixture(module)
    if alias:
        for task in ("selected", "mixed"):
            row = slots[task][0]
            row["replaceable_slots"] = row.pop("replaceable")
        assert module.build_opencode_jobs(slots, challenges, baseline_submission=primary) == jobs
    _execute_guard(nb, (challenges, primary, slots, jobs), tmp_path, monkeypatch, hidden=hidden)


@pytest.mark.parametrize("recipe", ["targeting", "gpu"])
@pytest.mark.parametrize("hidden", [True, False], ids=["hidden", "public"])
@pytest.mark.parametrize("defect, error", [
    ("missing-job", "KGMon-selected or missing-answer"),
    ("extra-job", "KGMon-selected or missing-answer"),
    ("duplicate-job", "KGMon-selected or missing-answer"),
    ("partial-parent", "not task-atomic"),
    ("replace-primary", "only attempt_2"),
    ("nonfinite-score", "must be finite"),
    ("stale-baseline", "does not match the current NVARC baseline"),
    ("conflicting-alias", "replaceable and replaceable_slots disagree"),
    ("missing-admission", "missing kgmon_admission"),
])
def test_repaired_handoff_keeps_rejection_guards(recipe, hidden, defect, error, tmp_path, monkeypatch):
    nb = _notebook(recipe)
    challenges, primary, slots, jobs = _fixture(_embedded_ensemble(nb, monkeypatch))
    row = slots["selected"][0]
    if defect == "missing-job":
        jobs = [j for j in jobs if j["task_id"] != "selected"]
    elif defect == "extra-job":
        jobs.append({"task_id": "control", "all_test_indices": [0]})
    elif defect == "duplicate-job":
        jobs.append(copy.deepcopy(jobs[0]))
    elif defect == "partial-parent":
        next(j for j in jobs if j["task_id"] == "mixed")["all_test_indices"] = [0]
    elif defect == "replace-primary":
        row["replaceable"] = ["attempt_1"]
    elif defect == "nonfinite-score":
        row["kgmon_admission"]["top1_score"] = float("nan")
    elif defect == "stale-baseline":
        row["attempt_1"]["grid"] = [[6]]
    elif defect == "conflicting-alias":
        row["replaceable_slots"] = ["attempt_1"]
    elif defect == "missing-admission":
        del row["kgmon_admission"]
    with pytest.raises((RuntimeError, ValueError), match=error):
        _execute_guard(nb, (challenges, primary, slots, jobs), tmp_path, monkeypatch, hidden=hidden)
