from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from drm.DenoisingRecursionModels.drm_runtime_retention import (
    cleanup_completed_cohort_storage,
)
import pytest
from scripts.kaggle_ensemble_storage import (
    PUBLISHED_RUNNER_SHA256,
    drm_overlay_source,
    patch_ensemble_runner,
    patch_reused_cohort_cleanup,
)


ARCHIVED_RUNNER = Path(__file__).parents[1] / (
    "eval_out/drm_fix_20260907/ensemble_audit/drm_runtime/kaggle_drm_runner.py"
)
RESUME_FIXTURE = Path(__file__).parent / "fixtures/kaggle_ensemble_resume_block.py"


@dataclass(frozen=True)
class _FakeCohort:
    label: str
    task_ids: tuple[str, ...]
    eval_task_ids: tuple[str, ...]
    root: Path


class _RecordingQueue:
    def __init__(self):
        self.queue = []

    def put(self, item):
        self.queue.append(item)


class _RecordingQueueModule:
    def __init__(self):
        self.created = None

    def Queue(self):
        self.created = _RecordingQueue()
        return self.created


def _fixture_resume_block() -> str:
    fixture = RESUME_FIXTURE.read_text(encoding="utf-8")
    assert "Provenance source_sha256: " + PUBLISHED_RUNNER_SHA256 in fixture
    assert "Provenance source_line_start: 2565" in fixture
    assert "Provenance source_line_end_exclusive: 2651" in fixture
    return fixture.split("# BEGIN_EXACT_BLOCK\n", 1)[1].split(
        "# END_EXACT_BLOCK\n", 1
    )[0]


def test_resume_commit_fixture_cleans_only_reused_cohorts(tmp_path):
    """Execute the exact archived block with fake I/O hooks on every checkout."""
    block = _fixture_resume_block()

    reused_root = tmp_path / "cohorts" / "cohort_0000"
    active_root = tmp_path / "cohorts" / "cohort_0001"
    reused = _FakeCohort("cohort_0000", ("cached_task",), ("cached_task",), reused_root)
    active = _FakeCohort("cohort_0001", ("fresh_task",), ("fresh_task",), active_root)
    cohorts = [reused, active]
    for cohort in cohorts:
        cohort.root.mkdir(parents=True)

    # This is the output footprint left by a completed cohort. The cached
    # prediction and metadata must survive; disposable payloads may be removed.
    (reused_root / "runs/fingerprint/adapt").mkdir(parents=True)
    (reused_root / "runs/fingerprint/eval/evaluators").mkdir(parents=True)
    (reused_root / "data/ttt").mkdir(parents=True)
    (reused_root / "cache/gpu_0").mkdir(parents=True)
    (reused_root / "runs/fingerprint/submission.json").write_text("{}")
    (reused_root / "runs/fingerprint/run_spec.json").write_text("{}")
    (reused_root / "runs/fingerprint/adapt/step_500.pt").write_bytes(b"checkpoint")
    (reused_root / "data/ttt/input.npy").write_bytes(b"dataset")
    (reused_root / "cache/gpu_0/kernel.bin").write_bytes(b"cache")
    (reused_root / "cache/gpu_0/metadata.json").write_text("{}")
    (active_root / "data/ttt/live.npy").parent.mkdir(parents=True)
    (active_root / "data/ttt/live.npy").write_bytes(b"active")

    challenges = {
        "cached_task": {"train": [{}], "test": [{}]},
        "fresh_task": {"train": [{}], "test": [{}]},
    }
    cached_prediction = {"cached_task": {"attempt_1": [[1]], "attempt_2": [[1]]}}
    merged_submission = {
        "cached_task": {"attempt_1": [[0]], "attempt_2": [[0]]},
        "fresh_task": {"attempt_1": [[0]], "attempt_2": [[0]]},
    }
    run_report = {"cohorts": {}}
    run_specs = {cohort.label: {"fingerprint": cohort.label} for cohort in cohorts}
    cohort_max_steps = {cohort.label: 1750 for cohort in cohorts}
    args = SimpleNamespace(
        resume=True,
        cleanup_completed_cohorts=True,
        ttt_sampling_mode="materialized_epochs",
        ttt_task_epochs_per_parent=3500,
        ttt_batch_size=12,
        airv_num_aug=8,
        ema_snapshot_every=0,
    )
    submission_path = tmp_path / "submission.json"
    report_path = tmp_path / "run_report.json"
    events = []
    queue_module = _RecordingQueueModule()

    def load_cached(cohort, *, run_spec, challenges):
        events.append(("load_cached", cohort.label))
        return cached_prediction if cohort.label == reused.label else None

    def atomic_write(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, sort_keys=True))
        events.append(("write", path.name))

    def validate(_submission, _challenges):
        events.append(("validate",))

    def estimate(*_args, **_kwargs):
        return {"critical_path_seconds": 0.0}

    def cleanup(cohort, details, *, enabled):
        # The hook proves the two atomic commits precede retention and uses the
        # real helper against the fake cohort tree.
        assert submission_path.is_file()
        assert report_path.is_file()
        events.append(("cleanup", cohort.label))
        return cleanup_completed_cohort_storage(
            cohort.root,
            status=str(details["status"]),
            enabled=enabled,
        )

    namespace = {
        "Path": Path,
        "queue": queue_module,
        "cohorts": cohorts,
        "cohort_run_specs": run_specs,
        "cohort_max_steps": cohort_max_steps,
        "gpu_count": 4,
        "args": args,
        "challenges": challenges,
        "all_challenges": challenges,
        "merged_submission": merged_submission,
        "run_report": run_report,
        "submission_path": submission_path,
        "report_path": report_path,
        "_load_cached_cohort_submission": load_cached,
        "_json_sha256": lambda value: "fake-run-fingerprint",
        "_atomic_write_json": atomic_write,
        "validate_submission": validate,
        "_estimate_run_plan": estimate,
        "_format_duration": lambda value: f"{value}s",
        "_cleanup_cohort_after_commit": cleanup,
    }
    wrapper = "from __future__ import annotations\n\ndef execute_block():\n" + block
    patched_wrapper = patch_reused_cohort_cleanup(wrapper)
    exec(compile(patched_wrapper, "<patched-resume-block>", "exec"), namespace)
    namespace["execute_block"]()

    assert merged_submission["cached_task"] == cached_prediction["cached_task"]
    assert events.index(("write", "submission.json")) < events.index(("cleanup", reused.label))
    assert events.index(("write", "run_report.json")) < events.index(("cleanup", reused.label))
    assert events[-1] == ("write", "run_report.json")
    assert run_report["cohorts"][reused.label]["storage_cleanup"]["status"] == "cleaned"
    assert (reused_root / "runs/fingerprint/submission.json").is_file()
    assert (reused_root / "runs/fingerprint/run_spec.json").is_file()
    assert (reused_root / "cache/gpu_0/metadata.json").is_file()
    assert not (reused_root / "runs/fingerprint/adapt/step_500.pt").exists()
    assert not (reused_root / "data/ttt/input.npy").exists()
    assert not (reused_root / "cache/gpu_0/kernel.bin").exists()
    assert (active_root / "data/ttt/live.npy").is_file()
    assert [cohort.label for cohort in queue_module.created.queue] == [active.label]


def test_resume_fixture_matches_archived_source_when_available():
    """Detect drift between the tracked small fixture and the downloaded runner."""
    if not ARCHIVED_RUNNER.is_file():
        pytest.skip(f"archived ensemble runner unavailable: {ARCHIVED_RUNNER}")
    source = ARCHIVED_RUNNER.read_text(encoding="utf-8")
    assert hashlib.sha256(source.encode()).hexdigest() == PUBLISHED_RUNNER_SHA256
    start = source.index("    prehydrated_cohorts: set[str] = set()\n")
    end = source.index("    state_lock = threading.Lock()\n", start)
    assert _fixture_resume_block() == source[start:end]


def test_actual_runner_overlay_install_smoke(tmp_path):
    """Install the complete overlay into a temporary copy of the exact runner."""
    if not ARCHIVED_RUNNER.is_file():
        pytest.skip(f"archived ensemble runner unavailable: {ARCHIVED_RUNNER}")
    original = ARCHIVED_RUNNER.read_bytes()
    assert hashlib.sha256(original).hexdigest() == PUBLISHED_RUNNER_SHA256
    runtime = tmp_path / "drm-runtime"
    runtime.mkdir()
    shutil.copy2(ARCHIVED_RUNNER, runtime / "kaggle_drm_runner.py")
    namespace = {"Path": Path, "json": json}
    exec(drm_overlay_source(), namespace)
    receipt = namespace["install_ensemble_drm_retention"](runtime)
    expected = hashlib.sha256(
        patch_ensemble_runner(original.decode("utf-8")).encode("utf-8")
    ).hexdigest()
    assert receipt["original_runner_sha256"] == PUBLISHED_RUNNER_SHA256
    assert receipt["patched_runner_sha256"] == expected
    assert receipt["solver_recipe_changed"] is False
    assert (runtime / "drm_runtime_retention.py").is_file()
    assert json.loads((runtime / "ensemble_storage_overlay.json").read_text())["patched_runner_sha256"] == expected
