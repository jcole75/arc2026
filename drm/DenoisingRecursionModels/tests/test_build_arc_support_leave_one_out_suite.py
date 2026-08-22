from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from dataset.build_arc_support_leave_one_out_suite import (
    main,
    make_support_leave_one_out_probe,
)


def test_each_support_pair_is_held_out_from_its_own_context() -> None:
    challenges = {
        "arc2_full120::abc": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
                {"input": [[5]], "output": [[6]]},
            ],
            "test": [{"input": [[9]], "output": [[8]]}],
        }
    }

    probe, solutions = make_support_leave_one_out_probe(challenges)

    assert list(probe) == [
        "arc2_full120::abc::support_loo_0",
        "arc2_full120::abc::support_loo_1",
        "arc2_full120::abc::support_loo_2",
    ]
    assert probe["arc2_full120::abc::support_loo_1"] == {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[5]], "output": [[6]]},
        ],
        "test": [{"input": [[3]]}],
    }
    assert solutions["arc2_full120::abc::support_loo_1"] == [[[4]]]
    assert [[9]] not in [row["input"] for task in probe.values() for row in task["test"]]

    challenges["arc2_full120::abc"]["train"][0]["input"][0][0] = 7
    assert probe["arc2_full120::abc::support_loo_1"]["train"][0]["input"] == [[1]]


def test_single_support_pair_fails_closed() -> None:
    with pytest.raises(ValueError, match="at least two support pairs"):
        make_support_leave_one_out_probe(
            {"group::bad": {"train": [{"input": [[0]], "output": [[1]]}]}}
        )


def test_missing_support_output_fails_closed() -> None:
    with pytest.raises(ValueError, match="invalid support pair"):
        make_support_leave_one_out_probe(
            {
                "group::bad": {
                    "train": [
                        {"input": [[0]]},
                        {"input": [[1]], "output": [[2]]},
                    ]
                }
            }
        )


def test_cli_builds_auditable_leave_one_out_dataset(tmp_path, monkeypatch) -> None:
    source = tmp_path / "challenges.json"
    source.write_text(
        json.dumps(
            {
                "arc15_hard100::task_1": {
                    "train": [
                        {"input": [[1]], "output": [[2]]},
                        {"input": [[3]], "output": [[4]]},
                    ],
                    "test": [{"input": [[9]], "output": [[8]]}],
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "probe"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_arc_support_leave_one_out_suite.py",
            "--source-challenges",
            str(source),
            "--output-dir",
            str(output),
            "--num-aug",
            "0",
        ],
    )

    assert main() == 0
    manifest = json.loads(
        (output / "support_leave_one_out_probe_manifest.json").read_text()
    )
    assert manifest["contains_query_labels"] is False
    assert manifest["held_pair_excluded_from_context"] is True
    assert manifest["additional_ttt_permitted"] is False
    assert manifest["source_task_count"] == 1
    assert manifest["pseudo_task_count"] == 2
    assert manifest["support_output_count"] == 2
    assert manifest["task_groups"] == {
        "arc15_hard100": {
            "pseudo_tasks": 2,
            "source_tasks": 1,
            "support_outputs": 2,
        }
    }
    assert np.load(output / "train" / "all__inputs.npy").shape == (2, 900)
    assert np.load(output / "test" / "all__inputs.npy").shape == (2, 900)
