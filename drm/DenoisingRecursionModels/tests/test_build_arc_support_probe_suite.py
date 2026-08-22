from __future__ import annotations

from dataset.build_arc_support_probe_suite import make_support_probe


def test_support_pairs_are_copied_to_probe_without_original_queries() -> None:
    challenges = {
        "arc2_full120::abc": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3, 4]], "output": [[5, 6]]},
            ],
            "test": [{"input": [[9, 9]]}],
        }
    }
    probe, solutions = make_support_probe(challenges)

    assert probe == {
        "arc2_full120::abc": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3, 4]], "output": [[5, 6]]},
            ],
            "test": [{"input": [[1]]}, {"input": [[3, 4]]}],
        }
    }
    assert solutions == {"arc2_full120::abc": [[[2]], [[5, 6]]]}

    # The probe owns independent nested lists.
    challenges["arc2_full120::abc"]["train"][0]["input"][0][0] = 8
    assert probe["arc2_full120::abc"]["test"][0]["input"] == [[1]]


def test_missing_support_output_fails_closed() -> None:
    try:
        make_support_probe(
            {"group::bad": {"train": [{"input": [[0]]}], "test": []}}
        )
    except ValueError as exc:
        assert "invalid support pair" in str(exc)
    else:
        raise AssertionError("missing support output should fail")
