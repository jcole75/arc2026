from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import pytest
from scripts import opencode_early_answer_worker as worker
from scripts import opencode_early_submission as publisher


@pytest.fixture
def setup(tmp_path):
    challenges = {"abcdef12": {"train": [{"input": [[1]], "output": [[2]]}],
                                "test": [{"input": [[4]]}, {"input": [[8]]}]},
                  "abcdef13": {"train": [{"input": [[2]], "output": [[3]]}],
                                "test": [{"input": [[1]]}]}}
    path = tmp_path / "challenges.json"
    path.write_text(json.dumps(challenges))
    options = dict(worker_root=tmp_path / "worker", output_root=tmp_path / "checkpoints",
                   challenges_path=path, run_id="test", run_started_unix=time.time() - 10)
    return options, challenges


def add_candidate(options, *, offset=1, exact=1, ordinal=0, fail_second=False):
    config = worker.WorkerConfig()
    source = ("def transform(grid):\n"
              + ("    if grid[0][0] == 8: raise ValueError('partial')\n" if fail_second else "")
              + f"    return [[(c + {offset}) % 10 for c in row] for row in grid]\n").encode()
    return worker.run_worker({
        "schema_version": worker.REQUEST_SCHEMA_VERSION, "run_id": "test",
        "task_id": "abcdef12", "snapshot_index": ordinal,
        "source_state": "nonstub_executable", "source_bytes": source,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "training_metrics": {"exact_pairs": exact, "pair_count": 1,
                             "cell_correct": exact, "cell_count": 1},
        "training_verifier_sha256": None,
        "challenge_manifest_sha256": hashlib.sha256(options["challenges_path"].read_bytes()).hexdigest(),
        "query_specs": [{"test_index": 0, "input": [[4]]}, {"test_index": 1, "input": [[8]]}],
        "source_observed_unix": 100.0,
        "task_terminal_at_source_observation": False,
        "lifecycle_evidence": "in_process_evaluator_event",
        "execution_policy_sha256": config.sha256(),
    }, options["worker_root"], config)


def test_real_worker_checkpoint_is_full_panel_durable_and_retry_safe(setup):
    options, _ = setup
    published = add_candidate(options)
    assert published["status"] == "published"
    before = time.time()
    receipt = publisher.publish_submission(**options)
    submission = json.loads(Path(receipt["submission_path"]).read_bytes())
    assert submission == {"abcdef12": [{"attempt_1": [[5]], "attempt_2": []},
                                       {"attempt_1": [[9]], "attempt_2": []}],
                          "abcdef13": [{"attempt_1": [], "attempt_2": []}]}
    assert receipt["available_queries"] == 2
    assert receipt["expected_queries"] == 3
    assert receipt["submission_durable_unix"] >= before
    assert receipt["startup_inclusive_seconds"] >= 10
    assert receipt["task_terminality"] == "unknown"
    assert receipt["query_labels_or_solutions_loaded"] is False
    assert publisher.publish_submission(**options) == receipt


def test_partial_second_answer_uses_training_rank_without_source_mixing(setup):
    options, _ = setup
    add_candidate(options)
    add_candidate(options, offset=2, exact=0, ordinal=1, fail_second=True)
    receipt = publisher.publish_submission(**options)
    submission = json.loads(Path(receipt["submission_path"]).read_bytes())
    assert submission["abcdef12"] == [{"attempt_1": [[5]], "attempt_2": [[6]]},
                                      {"attempt_1": [[9]], "attempt_2": []}]


@pytest.mark.parametrize("corruption", ["candidate", "receipt", "marker"])
def test_corrupt_completed_candidate_rejected(setup, corruption):
    options, _ = setup
    add_candidate(options)
    suffix = "COMPLETE" if corruption == "marker" else corruption
    path = next(options["worker_root"].glob(f"candidates/*/*.{suffix}.json"))
    path.write_text('{}')
    with pytest.raises(ValueError):
        publisher.publish_submission(**options)
    assert not list(options["output_root"].glob("snapshots/*/COMPLETE.json"))


def test_no_candidates_and_incomplete_artifacts_preserve_empty_panel(setup):
    options, _ = setup
    directory = options["worker_root"] / "candidates" / "abcdef12"
    directory.mkdir(parents=True)
    (directory / "unfinished.candidate.json").write_text("broken")
    result = publisher.publish_submission(**options)
    assert result["available_queries"] == 0
    assert result["expected_queries"] == 3


def test_query_labels_are_rejected_before_publication(setup):
    options, challenges = setup
    challenges["abcdef12"]["test"][0]["output"] = [[5]]
    options["challenges_path"].write_text(json.dumps(challenges))
    with pytest.raises(ValueError):
        publisher.publish_submission(**options)
    assert not options["output_root"].exists()


def test_cross_run_candidates_rejected(setup):
    options, _ = setup
    add_candidate(options)
    with pytest.raises(ValueError, match="provenance"):
        publisher.publish_submission(**{**options, "run_id": "another-run"})
