from __future__ import annotations

import bz2
import copy
import importlib.util
import math
from pathlib import Path
import pickle
import sys

import pytest
from scripts.arcsmith_kgmon_admission_20260927 import (
    DEFAULT_FRACTION,
    prepare_kgmon_admission,
)


def _getter(samples):
    """Small faithful KGMon getter: higher is better."""
    values = []
    for sample in samples:
        aug = sample.get("score_aug")
        if aug is not None and len(aug):
            values.extend(float(value) for value in aug)
        else:
            values.append(float(sample["beam_score"]))
    return len(values) - sum(values) / len(values)


def _row(attempt_1, attempt_2, *, keep_2=True):
    kept = ["attempt_1"] + (["attempt_2"] if keep_2 else [])
    empty = [] if keep_2 else ["attempt_2"]
    return {
        "kept": kept,
        "empty": empty,
        "attempt_1": {"grid": copy.deepcopy(attempt_1), "keep": True},
        "attempt_2": {"grid": copy.deepcopy(attempt_2), "keep": keep_2},
    }


def _fixture(scores, *, keep_2=True):
    task_ids = [f"task-{index}" for index in range(len(scores))]
    submission = {}
    challenges = {}
    slots = {}
    decoded = {}
    for index, score in enumerate(scores):
        task_id = task_ids[index]
        first = [[index + 1]]
        second = [[9 - index]]
        submission[task_id] = [{"attempt_1": first, "attempt_2": second}]
        challenges[task_id] = {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[index + 3]], "output": [[99]]}],
        }
        slots[task_id] = [_row(first, second, keep_2=keep_2)]
        decoded[f"{task_id}_0"] = [
            {"solution": first, "score_aug": [float(score)]},
        ]
    return submission, challenges, slots, decoded


@pytest.mark.parametrize("fraction", [0.10, 0.25])
def test_selects_lowest_scores_with_default_direction_and_ceil(fraction):
    # KGMon = number of samples minus mean augmentation score; lower is
    # weaker.  Higher augmentation score therefore makes the first row the
    # lowest KGMon item.
    submission, challenges, slots, decoded = _fixture([3.0, 2.0, 1.0, 0.0])
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=fraction
    )

    assert receipt["fraction"] == fraction
    assert receipt["select_count"] == math.ceil(fraction * 4)
    assert receipt["selected_query_ids"] == ["task-0_0"]
    assert output["task-0"][0]["replaceable"] == ["attempt_2"]
    admission = output["task-0"][0]["kgmon_admission"]
    assert admission["metric"] == "score_kgmon"
    assert admission["top1_score"] == pytest.approx(-2.0)
    assert admission["top1_grid"] == [[1]]
    assert admission["replacement_guard"]["must_differ_from_baseline_attempts"] == [
        "attempt_1",
        "attempt_2",
    ]
    assert DEFAULT_FRACTION == 0.25


def test_boundary_tie_detects_next_row_even_when_total_tie_count_is_at_cutoff():
    submission, challenges, slots, decoded = _fixture([3.0, 2.0, 1.0])
    _output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=2 / 3
    )

    # No score tie crosses the cutoff in this first control.
    assert receipt["selected_query_ids"] == ["task-0_0", "task-1_0"]
    assert receipt["boundary_score"] == pytest.approx(-1.0)
    assert receipt["boundary_tie"] is False

    # Make the boundary tie occur at rank 2 rather than rank 1.
    submission, challenges, slots, decoded = _fixture([3.0, 2.0, 2.0, 0.0])
    _output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=0.5
    )
    assert receipt["selected_query_ids"] == ["task-0_0", "task-1_0"]
    assert receipt["boundary_tie"] is True


def test_legitimate_zero_grid_is_label_free_but_existing_hole_waits_after_full_pairs():
    submission, challenges, slots, decoded = _fixture([0.5], keep_2=False)
    submission["task-0"][0]["attempt_1"] = [[0]]
    slots["task-0"][0]["attempt_1"]["grid"] = [[0]]
    decoded["task-0_0"][0]["solution"] = [[0]]
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=1.0
    )

    assert receipt["selected_query_ids"] == []
    assert output["task-0"][0]["empty"] == ["attempt_2"]
    assert "replaceable" not in output["task-0"][0]
    assert "kgmon_admission" not in output["task-0"][0]
    assert receipt["existing_hole_order_after_selected"] == ["task-0_0"]
    assert receipt["excluded"][0]["excluded_reason"] == "primary_pair_incomplete"


def test_attempt1_only_hole_is_recorded_but_never_enters_kgmon_cohort():
    submission, challenges, slots, decoded = _fixture([0.5])
    slots["task-0"][0]["kept"] = ["attempt_2"]
    slots["task-0"][0]["empty"] = ["attempt_1"]
    slots["task-0"][0]["attempt_1"]["keep"] = False
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=1.0
    )

    assert receipt["selected_count"] == 0
    assert receipt["existing_hole_order_after_selected"] == ["task-0_0"]
    assert receipt["excluded"][0]["missing_slots"] == ["attempt_1"]
    assert "kgmon_admission" not in output["task-0"][0]


def test_numpy_score_aug_is_normalized_and_missing_or_nonfinite_metadata_excluded():
    np = pytest.importorskip("numpy")
    submission, challenges, slots, decoded = _fixture([0.5, 0.9, 1.0])
    decoded["task-0_0"][0]["score_aug"] = np.asarray([0.5, 0.6])
    decoded["task-1_0"][0].pop("score_aug")
    decoded["task-1_0"][0].pop("beam_score", None)
    decoded["task-2_0"][0]["score_aug"] = [float("nan")]
    _output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=1.0
    )

    assert receipt["selected_query_ids"] == ["task-0_0"]
    reasons = {row["query"]: row["excluded_reason"] for row in receipt["excluded"]}
    assert reasons["task-1_0"] == "baseline_score_unknown"
    assert reasons["task-2_0"] == "baseline_score_unknown"
    assert receipt["unknown_score_count"] == 2


def test_decoder_999_missing_score_sentinel_is_not_a_confidence_value():
    submission, challenges, slots, decoded = _fixture([0.5])
    decoded["task-0_0"][0] = {"solution": [[1]], "beam_score": 999.0}
    _output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=1.0
    )

    assert receipt["selected_count"] == 0
    assert receipt["excluded"][0]["excluded_reason"] == "baseline_score_unknown"
    assert receipt["excluded_counts"]["baseline_score_unknown"] == 1


def test_stale_grid_is_rejected_before_annotations_and_unknown_stale_sidecar_is_reported():
    submission, challenges, slots, decoded = _fixture([0.5])
    original = copy.deepcopy(slots)
    slots["task-0"][0]["attempt_1"]["grid"] = [[8]]
    with pytest.raises(ValueError, match="does not match current baseline"):
        prepare_kgmon_admission(submission, challenges, slots, decoded, _getter)
    assert "kgmon_admission" not in slots["task-0"][0]
    assert "kgmon_admission" not in original["task-0"][0]


def test_input_only_digest_does_not_read_test_outputs_or_train_labels():
    submission, challenges, slots, decoded = _fixture([0.5])

    class Guarded(dict):
        def __getitem__(self, key):
            if key == "output":
                raise AssertionError("label read during admission")
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key == "output":
                raise AssertionError("label read during admission")
            return super().get(key, default)

    challenges["task-0"]["train"] = [Guarded(input=[[1]], output=[[2]])]
    challenges["task-0"]["test"] = [Guarded(input=[[3]], output=[[99]])]
    _output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, _getter, fraction=1.0
    )

    assert receipt["labels_used_for_selection"] is False
    assert receipt["label_free"] is True


def _load_immutable_v13_decoder(tmp_path):
    runtime_dir = tmp_path / "runtime_import"
    runtime_dir.mkdir()
    (runtime_dir / "runtime_compat.py").write_text("# CPU test stub\n", encoding="utf-8")
    decoder_path = (
        Path(__file__).parents[1]
        / "work/arcsmith_score625_audit_20260925/execution_v12_output/frozen_nvarc/arc_decoder.py"
    )
    assert decoder_path.is_file()
    sys.path.insert(0, str(runtime_dir))
    try:
        name = "arc_decoder_immutable_v13_test"
        spec = importlib.util.spec_from_file_location(name, decoder_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(runtime_dir))


def _write_decoder_sidecar(directory, filename, rows):
    with bz2.BZ2File(directory / filename, "w") as handle:
        pickle.dump(rows, handle)


def test_immutable_v13_decoder_sidecars_use_actual_kgmon_and_reject_loader_sentinels(tmp_path):
    decoder_module = _load_immutable_v13_decoder(tmp_path)
    sidecars = tmp_path / "sidecars"
    sidecars.mkdir()

    # The baseline has repeated candidates with unequal augmentation lengths;
    # the actual decoder getter must receive these unchanged sidecar records.
    _write_decoder_sidecar(
        sidecars,
        "task-0_0.view0",
        [
            {"solution": [[1]], "score_aug": [3.0, 3.0]},
            {"solution": [[1]], "score_aug": [5.0]},
            {"solution": [[2]], "score_aug": [6.0, 6.0, 6.0]},
        ],
    )
    # No beam_score causes the immutable loader to inject score_aug=[999.0].
    _write_decoder_sidecar(sidecars, "task-1_0.view0", [{"solution": [[1]]}])
    _write_decoder_sidecar(
        sidecars,
        "task-2_0.view0",
        [{"solution": [[1]], "score_aug": [float("nan")]}],
    )

    decoder = decoder_module.ArcDecoder(None, n_guesses=2)
    decoder.load_decoded_results(str(sidecars))
    assert set(decoder.decoded_results) == {"task-0_0", "task-1_0", "task-2_0"}

    submission = {
        task_id: [{"attempt_1": [[1]], "attempt_2": [[3]]}]
        for task_id in ("task-0", "task-1", "task-2")
    }
    challenges = {
        task_id: {"train": [{"input": [[4]], "output": [[5]]}], "test": [{"input": [[6]]}]}
        for task_id in ("task-0", "task-1", "task-2")
    }
    slots = {task_id: [_row([[1]], [[3]])] for task_id in submission}
    output, receipt = prepare_kgmon_admission(
        submission,
        challenges,
        slots,
        decoder,
        decoder_module.getter_kgmon,
        fraction=1.0,
    )

    # Actual KGMon averages per-sample means: 2 - mean(3, 5) = -2.  This is
    # not the pooled mean (-5/3).  The competing grid scores lower (-4), so
    # the baseline remains top-1 while its absolute score is weakest.
    assert receipt["selected_query_ids"] == ["task-0_0"]
    assert output["task-0"][0]["kgmon_admission"]["top1_score"] == pytest.approx(-2.0)
    reasons = {row["query"]: row["excluded_reason"] for row in receipt["excluded"]}
    assert reasons["task-1_0"] == "baseline_score_unknown"
    assert reasons["task-2_0"] == "baseline_score_unknown"
    assert receipt["unknown_counts"]["score_aug_sentinel"] == 1
    assert receipt["unknown_counts"]["nonfinite_score"] == 1
