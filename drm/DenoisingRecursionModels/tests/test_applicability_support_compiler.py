from pathlib import Path

import pytest

from applicability_support_compiler_data import (
    ApplicabilityEligibility,
    COLOR_PERMUTATION,
    RULE_LEVELS,
    compilation_digest,
    compile_leave_one_out,
    compile_test_queries,
    component_metrics,
    family_partition,
    locked_task_ids,
    permute_task,
    query_coverage,
    transform_grid,
    transform_task,
)


def _mixed_task():
    return {
        "train": [
            {
                "input": [[1, 0, 2], [0, 0, 0]],
                "output": [[3, 0, 2], [0, 0, 0]],
            },
            {
                "input": [[1, 0, 2], [1, 0, 2]],
                "output": [[3, 0, 2], [3, 0, 2]],
            },
            {
                "input": [[1, 1, 0], [0, 2, 2]],
                "output": [[3, 3, 0], [0, 2, 2]],
            },
        ],
        "test": [{"input": [[1, 0, 2], [1, 0, 2]]}],
    }


def _item():
    return ApplicabilityEligibility(
        task_id="toy",
        family="toy-family",
        partition="coverage",
        demonstrations=3,
        queries=1,
        components=6,
    )


def test_registered_rule_order_is_stable():
    assert RULE_LEVELS[0] == "global"
    assert RULE_LEVELS[-1] == "color_role+shape_orbit+size_rank"
    assert len(RULE_LEVELS) == 8


def test_role_rule_selects_changed_component_and_negative_stratum():
    compilation = compile_test_queries(_mixed_task(), _item())[0]
    assert [decision.selected for decision in compilation.decisions] == [True, False]
    assert [decision.rule_level for decision in compilation.decisions] == [
        "color_role",
        "color_role",
    ]
    assert compilation.mask == ((1, 0, 0), (1, 0, 0))


def test_color_permutation_preserves_decisions_and_mask():
    original = compile_test_queries(_mixed_task(), _item())[0]
    permuted = compile_test_queries(
        permute_task(_mixed_task(), COLOR_PERMUTATION), _item()
    )[0]
    assert original.mask == permuted.mask
    assert [value.selected for value in original.decisions] == [
        value.selected for value in permuted.decisions
    ]


def test_all_d4_transforms_preserve_transformed_mask():
    original = compile_test_queries(_mixed_task(), _item())[0]
    for transform_id in range(8):
        transformed = compile_test_queries(
            transform_task(_mixed_task(), transform_id), _item()
        )[0]
        assert transformed.mask == tuple(
            tuple(row) for row in transform_grid(original.mask, transform_id)
        )


def test_one_support_demonstration_forces_abstention():
    task = _mixed_task()
    task["train"] = task["train"][:1]
    compilation = compile_test_queries(task, _item())[0]
    assert all(value.selected is None for value in compilation.decisions)
    assert sum(sum(row) for row in compilation.mask) == 0


def test_metrics_and_coverage_are_component_and_cell_aware():
    records = compile_leave_one_out(_mixed_task(), _item())
    metrics = component_metrics(records)
    assert metrics["records"] > 0
    assert metrics["selected_records"] > 0
    assert metrics["unselected_records"] > 0
    coverage = query_coverage(compile_test_queries(_mixed_task(), _item()))
    assert coverage["positive_tasks"] == 1
    assert coverage["selected_components"] == 1
    assert coverage["unselected_components"] == 1


def test_digest_and_family_partition_are_deterministic():
    first = compile_test_queries(_mixed_task(), _item())
    second = compile_test_queries(_mixed_task(), _item())
    assert compilation_digest(first) == compilation_digest(second)
    assert family_partition("rare|fewcomp|lowshape|uniform") == family_partition(
        "rare|fewcomp|lowshape|uniform"
    )


def test_prior_study_union_is_exactly_248_tasks():
    root = Path(__file__).resolve().parents[1]
    manifests = (
        root / "results" / "support_role_binder_20260810_v1" / "manifest.json",
        root / "results" / "support_spatial_binder_20260810_v1" / "manifest.json",
        root
        / "results"
        / "deterministic_support_program_compiler_20260810_v2"
        / "manifest.json",
    )
    if not all(path.is_file() for path in manifests):
        pytest.skip("historical result manifests are not present in this checkout")
    locked = locked_task_ids(*manifests)
    assert len(locked) == 248
