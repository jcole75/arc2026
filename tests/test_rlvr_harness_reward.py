import pytest

from scripts.rlvr_harness_reward import harness_reward, training_metrics, task_training_metrics


def test_training_metrics_recovers_passed_and_partial_pairs():
    record = {
        "source_written": True,
        "training_ok_final": False,
        "error": (
            "FAILED on training pairs (training labels only):\n"
            "training pair 0: MISMATCH matched=81/100 accuracy=0.8100 first_differences=[]\n"
            "training pair 2: ERROR TypeError: broken\n\ntraining verification failed"
        ),
    }
    metrics = training_metrics(record, 3)
    assert metrics["pair_accuracies"] == [0.81, 1.0, 0.0]
    assert metrics["exact_pairs"] == 1
    assert metrics["exact_pair_fraction"] == pytest.approx(1 / 3)
    assert metrics["minimum_pair_accuracy"] == 0.0
    assert metrics["mean_pair_accuracy"] == pytest.approx(1.81 / 3)


def test_training_metrics_fail_closed_without_verifier_receipt():
    metrics = training_metrics({
        "source_written": True,
        "training_ok_final": False,
        "error": "unexpected harness failure",
    }, 2)
    assert metrics["pair_accuracies"] == [0.0, 0.0]
    assert metrics["exact_pairs"] == 0


def test_harness_reward_keeps_query_exactness_dominant():
    perfect = training_metrics({"source_written": True, "training_ok_final": True}, 3)
    failed = training_metrics({"source_written": True, "training_ok_final": False}, 3)
    training_only = harness_reward(
        query_exact_fraction=0.0, generated_tokens=0, metrics=perfect
    )
    query_solve = harness_reward(
        query_exact_fraction=1.0, generated_tokens=0, metrics=failed
    )
    assert training_only == pytest.approx(1.8)
    assert query_solve == pytest.approx(2.05)
    assert query_solve > training_only


def test_harness_reward_penalizes_tokens_but_preserves_dense_contrast():
    close = training_metrics({
        "source_written": True,
        "training_ok_final": False,
        "error": "training pair 0: MISMATCH matched=90/100 accuracy=0.9000",
    }, 1)
    broken = training_metrics({"source_written": False, "training_ok_final": False}, 1)
    assert harness_reward(
        query_exact_fraction=0.0, generated_tokens=32768, metrics=close
    ) > harness_reward(
        query_exact_fraction=0.0, generated_tokens=0, metrics=broken
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_grouped_task_counts_training_receipt_once(count):
    task = {"train": [{}, {}], "test": [{}] * count}
    records = [{"task_id": "task", "test_index": i, "source_written": True,
                "training_ok_final": True, "solver_source_final": "def transform(g): return g"}
               for i in range(count)]
    metrics = task_training_metrics(records, "task", task, [{}] * count)
    assert metrics["total_pairs"] == 2
    assert metrics["exact_pairs"] == 2
    assert harness_reward(query_exact_fraction=1, generated_tokens=0, metrics=metrics) == 3.8


@pytest.mark.parametrize("mutation,match", [
    (lambda rows: rows.pop(), "cardinality"),
    (lambda rows: rows[1].update(test_index=0), "test-index"),
    (lambda rows: rows[1].update(task_id="foreign"), "foreign"),
    (lambda rows: rows[1].update(training_ok_final=False), "receipts disagree"),
    (lambda rows: rows[1].update(solver_source_final="different"), "sources disagree"),
])
def test_multi_query_rejects_incomplete_or_conflicting_receipts(mutation, match):
    rows = [{"task_id": "task", "test_index": i, "source_written": True,
             "training_ok_final": True} for i in range(2)]
    mutation(rows)
    with pytest.raises(ValueError, match=match):
        task_training_metrics(rows, "task", {"train": [{}], "test": [{}, {}]}, [{}, {}])


def test_metrics_use_pixel_counts_without_rounding():
    metrics = training_metrics({"source_written": True, "error":
        "training pair 0: MISMATCH matched=2/3 accuracy=0.6667"}, 2)
    assert metrics["pair_accuracies"] == [2/3, 1]


@pytest.mark.parametrize("detail", [
    "matched=3/3 accuracy=1.0000", "matched=4/3 accuracy=1.3333",
    "matched=1/0 accuracy=0.0", "matched=1/3 accuracy=0.9000", "accuracy=1.2",
])
def test_metrics_reject_corrupt_mismatch_receipt(detail):
    with pytest.raises(ValueError):
        training_metrics({"source_written": True, "error": "training pair 0: MISMATCH " + detail}, 1)


def test_metrics_reject_duplicate_pair_receipt():
    with pytest.raises(ValueError, match="duplicate"):
        training_metrics({"source_written": True, "error":
            "training pair 0: ERROR x\ntraining pair 0: ERROR y"}, 2)


def test_solver_exception_cannot_spoof_partial_accuracy():
    result = training_metrics({"source_written": True, "error":
        "training pair 0: ERROR RuntimeError: matched=99/100 accuracy=0.9900"}, 1)
    assert result["mean_pair_accuracy"] == 0
    assert result["exact_pairs"] == 0
