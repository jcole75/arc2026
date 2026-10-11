import json

import pytest

from scripts.opsd import continue_c1d_h100_20261011 as c1d


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_whole_row_filter_preserves_metadata_and_masks(tmp_path):
    rows = [{"task": str(i), "input_ids": list(range(n)), "loss_mask": [0] + [1] * (n - 1),
             "candidate_sha256": str(i)} for i, n in enumerate((3, 8, 4))]
    source, filtered = tmp_path / "original", tmp_path / "kept"
    write_rows(source, rows)
    write_rows(filtered, [rows[0], rows[2]])
    kept, receipt = c1d.verify_filtered(source, filtered, 4)
    assert kept == [rows[0], rows[2]]
    assert receipt["dropped_rows"] == 1
    changed = dict(rows[2], candidate_sha256="different")
    write_rows(filtered, [rows[0], changed])
    with pytest.raises(ValueError, match="whole-row filter"):
        c1d.verify_filtered(source, filtered, 4)


def terminal_training(best=.4):
    return {"final": True, "baseline_eval_loss": .5, "best_eval_loss": best,
            "min_eval_improvement": .0001, "passed_loss_gate": best < .5,
            "task_disjoint": True, "seen_train_rows": 144, "train_rows": 144}


def test_oom_is_not_an_experimental_failure():
    guard = {"reason": "child_failed", "returncode": 1}
    outcome, _ = c1d.training_outcome(guard, None, [{"step": 0, "eval_loss": .5}], False,
                                     "torch.OutOfMemoryError: CUDA out of memory")
    assert outcome == "oom"


def test_measured_loss_failure_stops_even_with_a_saved_adapter():
    receipt = terminal_training(.49995)
    log = [{"step": 0, "eval_loss": .5}, {"step": 27, "eval_loss": .49995}]
    outcome, _ = c1d.training_outcome({"reason": "child_failed", "returncode": 2}, receipt,
                                     log, True, "")
    assert outcome == "experimental_failure"


@pytest.mark.parametrize("reason,rc,exists,expected", [
    ("completed", 0, True, "passed"),
    ("job_deadline", 1, True, "infrastructure"),
    ("completed", 0, False, "infrastructure"),
])
def test_passing_loss_requires_clean_finish_and_best_adapter(reason, rc, exists, expected):
    outcome, _ = c1d.training_outcome({"reason": reason, "returncode": rc}, terminal_training(),
                                     [{"step": 0, "eval_loss": .5}, {"step": 27, "eval_loss": .4}],
                                     exists, "")
    assert outcome == expected


def test_partial_eval_cannot_be_called_experimental_no_go():
    comparison = {"paired": {"shared_outputs": 24, "paired_new_solves": 1,
                              "candidate_tokens_per_solve": 10, "base_tokens_per_solve": 20},
                  "base_completeness": {"records": 172, "missing": [], "errors_or_unknown_tokens": [1] * 5},
                  "candidate_completeness": {"missing": [1]}}
    assert c1d.paired_pass(comparison) == (False, False)
    comparison["paired"]["shared_outputs"] = 167
    comparison["candidate_completeness"]["missing"] = []
    assert c1d.paired_pass(comparison) == (True, True)


def test_budget_counts_only_c1d_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(c1d, "ROOT", tmp_path)
    for stage, elapsed in (("generation", 7982.99), ("gate2", 971.03),
                           ("gate2_retry", 5000), ("gate2_retry2", 1000), ("gate3", 120)):
        path = tmp_path / stage
        path.mkdir()
        (path / "guard.json").write_text(json.dumps({"elapsed_seconds": elapsed}))
    controller = c1d.Continuation.__new__(c1d.Continuation)
    assert controller.gpu_used() == 6120
