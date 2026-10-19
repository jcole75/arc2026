from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from scripts.arcsmith_kgmon_admission_20260927 import prepare_kgmon_admission


_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_ensemble_candidates_20260928.py"
_SPEC = importlib.util.spec_from_file_location("analyze_ensemble_candidates_20260928", _MODULE_PATH)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
build_merges = _MODULE.build_merges
freeze_and_score = _MODULE.freeze_and_score
load_kgmon_scores = _MODULE._load_kgmon_scores
production_sha256 = _MODULE._production_sha256


def _grid(value: int) -> list[list[int]]:
    return [[value]]


def _fixtures() -> tuple[dict, dict, list[dict], dict]:
    challenges = {
        "task_a": {"train": [], "test": [{"input": _grid(0)}, {"input": _grid(0)}]},
        "task_b": {"train": [], "test": [{"input": _grid(0)}]},
    }
    primary = {
        "task_a": [
            {"attempt_1": _grid(1), "attempt_2": _grid(2)},
            {"attempt_1": _grid(3), "attempt_2": _grid(4)},
        ],
        "task_b": [{"attempt_1": _grid(5), "attempt_2": _grid(6)}],
    }
    secondary = {
        "task_a": [
            {"attempt_1": _grid(1), "attempt_2": _grid(7)},
            {"attempt_1": _grid(8), "attempt_2": _grid(3)},
        ],
        "task_b": [{"attempt_1": _grid(6), "attempt_2": _grid(5)}],
    }
    solutions = {"task_a": [_grid(7), _grid(8)], "task_b": [_grid(5)]}
    return challenges, primary, [secondary], solutions


def test_strict_task_query_and_grid_validation() -> None:
    challenges, primary, secondaries, _solutions = _fixtures()
    malformed = {**primary, "task_a": [primary["task_a"][0]]}
    with pytest.raises(ValueError, match="query rows"):
        build_merges(challenges, malformed, secondaries)

    ragged = json.loads(json.dumps(primary))
    ragged["task_b"][0]["attempt_1"] = [[1, 2], [3]]
    with pytest.raises(ValueError, match="rectangular"):
        build_merges(challenges, ragged, secondaries)

    oversized = json.loads(json.dumps(primary))
    oversized["task_b"][0]["attempt_1"] = [[1] for _ in range(31)]
    with pytest.raises(ValueError, match="height exceeds 30"):
        build_merges(challenges, oversized, secondaries)


def _slot_report_for(primary: dict) -> dict:
    slots = {}
    for task_id, rows in primary.items():
        slots[task_id] = []
        for row in rows:
            slots[task_id].append(
                {
                    "kept": ["attempt_1", "attempt_2"],
                    "empty": [],
                    "attempt_1": {
                        "grid": row["attempt_1"],
                        "occurrences": 1,
                        "copy_input": False,
                        "keep": True,
                    },
                    "attempt_2": {
                        "grid": row["attempt_2"],
                        "occurrences": 1,
                        "copy_input": False,
                        "keep": True,
                    },
                }
            )
    return {"format_version": "test", "slots": slots}


def test_slot_report_controls_sentinel_and_fills_both_missing_slots(tmp_path: Path) -> None:
    challenges, primary, secondaries, solutions = _fixtures()
    primary["task_a"][0] = {"attempt_1": _grid(0), "attempt_2": _grid(0)}
    secondaries[0]["task_a"][0] = {"attempt_1": _grid(9), "attempt_2": _grid(8)}
    slot_report = _slot_report_for(primary)
    slot_report["slots"]["task_a"][0]["kept"] = []
    slot_report["slots"]["task_a"][0]["empty"] = ["attempt_1", "attempt_2"]
    slot_report["slots"]["task_a"][0]["attempt_1"]["occurrences"] = 0
    slot_report["slots"]["task_a"][0]["attempt_2"]["occurrences"] = 0
    slot_report["slots"]["task_a"][0]["attempt_1"]["keep"] = False
    slot_report["slots"]["task_a"][0]["attempt_2"]["keep"] = False
    methods, info = build_merges(
        challenges, primary, secondaries, primary_slot_report=slot_report
    )

    assert methods["hole_fill"]["task_a"][0] == {"attempt_1": _grid(9), "attempt_2": _grid(8)}
    assert methods["one_each_distinct"]["task_a"][0] == {
        "attempt_1": _grid(9),
        "attempt_2": _grid(8),
    }
    assert info["primary_missing_slot_count"] == 2
    assert "task_a::0::attempt_1" in info["method_missing_slots"]["primary"]

    # [[0]] is a real grid, but the occurrence report marks these two primary
    # slots as absent, so a sentinel cannot score as a solved answer.
    solutions["task_a"][0] = _grid(0)
    solution_path = tmp_path / "solutions.json"
    slot_report_path = tmp_path / "slot_report.json"
    solution_path.write_text(json.dumps(solutions))
    slot_report_path.write_text(json.dumps(slot_report))
    report = freeze_and_score(
        challenges=challenges,
        primary=primary,
        secondaries=secondaries,
        output_dir=tmp_path / "frozen",
        solutions_path=solution_path,
        primary_slot_report_path=slot_report_path,
    )
    assert report["scoring"]["methods"]["primary"]["top1_query_hits"] == 1


def test_merges_protect_primary_slot_one_and_low_quartile_is_label_blind() -> None:
    challenges, primary, secondaries, _solutions = _fixtures()
    methods, info = build_merges(
        challenges,
        primary,
        secondaries,
        {"task_a::0": 0.2, "task_a::1": 0.5, "task_b::0": float("inf")},
    )

    for name, submission in methods.items():
        for task_id, rows in primary.items():
            for query_index, row in enumerate(rows):
                assert submission[task_id][query_index]["attempt_1"] == row["attempt_1"], name

    assert methods["low_quartile"]["task_a"][0]["attempt_2"] == _grid(7)
    assert methods["low_quartile"]["task_a"][1]["attempt_2"] == _grid(4)
    assert methods["low_quartile"]["task_b"][0]["attempt_2"] == _grid(6)
    assert info["low_quartile"]["selected_query_keys"] == ["task_a::0"]


def test_low_quartile_denominator_is_independent_of_novel_secondary(tmp_path: Path) -> None:
    """Duplicates/absent candidates must not move the KGMon cutoff."""
    challenges = {
        f"task_{index}": {"train": [], "test": [{"input": _grid(0)}]}
        for index in range(5)
    }
    primary = {
        f"task_{index}": [{"attempt_1": _grid(index + 1), "attempt_2": _grid((index + 6) % 10)}]
        for index in range(5)
    }
    secondary = {
        f"task_{index}": [{"attempt_1": _grid(index + 1), "attempt_2": _grid((index + 6) % 10)}]
        for index in range(5)
    }
    # Only the first, third, fourth and fifth rows have a novel candidate.
    # The second row is deliberately duplicate-only and must still occupy its
    # place in the five-row finite-score quartile denominator.
    secondary["task_0"][0]["attempt_2"] = _grid(7)
    secondary["task_2"][0]["attempt_2"] = _grid(9)
    secondary["task_3"][0]["attempt_2"] = _grid(0)
    secondary["task_4"][0]["attempt_2"] = []
    slot_report = _slot_report_for(primary)
    score_path = tmp_path / "nvarc_kgmon_admission.json"
    score_path.write_text(
        json.dumps(
            {
                "records": [
                    {"task_id": f"task_{index}", "query": 0, "top1_score": 0.1 * (index + 1)}
                    for index in range(5)
                ]
            }
        )
    )

    scores = load_kgmon_scores(score_path)
    methods, info = build_merges(challenges, primary, [secondary], scores, slot_report)

    low = info["low_quartile"]
    assert low["eligible_count"] == 5
    assert low["selected_count"] == 2  # ceil(5 * .25), before novelty gating
    assert low["selected_query_keys"] == ["task_0::0", "task_1::0"]
    assert low["replacement_query_keys"] == ["task_0::0"]
    assert low["selected_without_novel_candidate"] == ["task_1::0"]
    assert methods["low_quartile"]["task_0"][0]["attempt_2"] == _grid(7)
    assert methods["low_quartile"]["task_1"][0] == primary["task_1"][0]


def test_actual_admission_annotations_bind_slot_report_and_baseline_hash(tmp_path: Path) -> None:
    """The analyzer accepts the production helper's annotated slot rows."""
    challenges = {
        f"task_{index}": {"train": [], "test": [{"input": _grid(0)}]}
        for index in range(5)
    }
    primary = {
        f"task_{index}": [{"attempt_1": _grid(index + 1), "attempt_2": _grid((index + 6) % 10)}]
        for index in range(5)
    }
    base_slots = _slot_report_for(primary)
    decoded = {
        f"task_{index}_0": [
            {"solution": primary[f"task_{index}"][0]["attempt_1"], "score_aug": [0.1 * (index + 1)]}
        ]
        for index in range(5)
    }
    annotated, receipt = prepare_kgmon_admission(
        primary,
        challenges,
        base_slots,
        decoded,
        lambda samples: float(samples[0]["score_aug"][0]),
    )
    assert receipt["selected_query_ids"] == ["task_0_0", "task_1_0"]
    annotated["baseline_submission_sha256"] = production_sha256(primary)
    scores = {f"task_{index}::0": 0.1 * (index + 1) for index in range(5)}

    _methods, info = build_merges(
        challenges,
        primary,
        [primary],
        scores,
        annotated,
    )
    assert info["low_quartile"]["selected_query_keys"] == ["task_0::0", "task_1::0"]
    assert info["low_quartile"]["replacement_query_keys"] == []

    stale = json.loads(json.dumps(annotated))
    stale["slots"]["task_0"][0]["attempt_1"]["grid"] = _grid(99)
    with pytest.raises(ValueError, match="not bound to attempt_1"):
        build_merges(challenges, primary, [primary], scores, stale)


def test_freeze_then_score_reports_deltas_and_oracle(tmp_path) -> None:
    challenges, primary, secondaries, solutions = _fixtures()
    challenge_path = tmp_path / "challenges.json"
    solution_path = tmp_path / "solutions.json"
    kgmon_path = tmp_path / "kgmon.json"
    challenge_path.write_text(json.dumps(challenges))
    solution_path.write_text(json.dumps(solutions))
    kgmon_path.write_text(json.dumps({"task_a::0": 0.2, "task_a::1": 0.5, "task_b::0": None}))
    report = freeze_and_score(
        challenges=challenges,
        primary=primary,
        secondaries=secondaries,
        output_dir=tmp_path / "frozen",
        solutions_path=solution_path,
        kgmon_path=kgmon_path,
    )

    assert report["frozen_merges"]["solutions_loaded_after_hash"] is True
    assert set(report["frozen_merges"]["sha256"]) == {
        "primary",
        "hole_fill",
        "one_each_distinct",
        "rank_vote",
        "low_quartile",
    }
    assert report["scoring"]["methods"]["primary"]["top2_query_hits"] == 1
    low = report["scoring"]["methods"]["low_quartile"]
    assert low["top2_query_hits"] == 2
    assert low["comparison_to_primary"]["added_top2_query_keys"] == ["task_a::0"]
    assert low["comparison_to_primary"]["lost_top2_query_keys"] == []
    oracle = report["scoring"]["oracle_union_upper_bound"]
    assert oracle["upper_bound"] is True
    assert oracle["top2_query_hits"] == 3
    assert (tmp_path / "frozen" / "audit.json").is_file()


def test_production_receipt_excludes_finite_ineligible_rows_and_binds_inputs(tmp_path: Path) -> None:
    challenges = {f"task_{i}": {"train": [], "test": [{"input": [[0]]}]} for i in range(5)}
    primary = {f"task_{i}": [{"attempt_1": [[i + 1]], "attempt_2": [[9]]}] for i in range(5)}
    decoded = {
        f"task_{i}_0": [{"solution": [[i + 1]], "score_aug": [0.1 * (i + 1)]}]
        for i in range(5)
    }
    # Finite baseline confidence is not sufficient: this baseline is not top1.
    decoded['task_4_0'].append({'solution': [[8]], 'score_aug': [0.99]})
    slots, receipt = prepare_kgmon_admission(
        primary, challenges, _slot_report_for(primary), decoded,
        lambda samples: float(samples[0]['score_aug'][0]),
    )
    assert receipt['eligible_count'] == 4
    assert any(row.get('eligible') is False and row.get('score') is not None for row in receipt['all_rows'])
    p = tmp_path / 'admission.json'
    p.write_text(json.dumps(receipt))
    scores = load_kgmon_scores(p, primary=primary, challenges=challenges)
    assert set(scores) == {f'task_{i}::0' for i in range(4)}
    wrapped = tmp_path / 'slot_report.json'
    wrapped.write_text(json.dumps({'slots': slots['slots'], 'kgmon_admission': receipt}))
    assert load_kgmon_scores(wrapped, primary=primary, challenges=challenges) == scores
    merged, info = build_merges(challenges, primary, [primary], scores, slots)
    assert info['low_quartile']['selected_query_keys'] == ['task_0::0']
    assert merged['low_quartile'] == primary
    with pytest.raises(ValueError, match='requires primary'):
        load_kgmon_scores(p)
    stale_primary = json.loads(json.dumps(primary))
    stale_primary['task_0'][0]['attempt_1'] = [[8]]
    with pytest.raises(ValueError, match='baseline digest'):
        load_kgmon_scores(p, primary=stale_primary, challenges=challenges)
    stale_challenges = json.loads(json.dumps(challenges))
    stale_challenges['task_0']['test'][0]['input'] = [[8]]
    with pytest.raises(ValueError, match='challenge digest'):
        load_kgmon_scores(p, primary=primary, challenges=stale_challenges)


def test_slot_status_overrules_occurrences_without_removing_valid_sidecarless_grids() -> None:
    challenges, primary, secondaries, _solutions = _fixtures()
    report = _slot_report_for(primary)
    # Production may preserve a nonzero candidate absent from its sidecar.
    report['slots']['task_a'][0]['attempt_1']['occurrences'] = 0
    # A below-floor candidate can instead be explicitly rejected despite counts.
    row = report['slots']['task_a'][1]
    row['attempt_2']['occurrences'] = 3
    row['attempt_2']['keep'] = False
    row['kept'] = ['attempt_1']
    row['empty'] = ['attempt_2']
    missing = _MODULE._validate_slot_report(report, primary, challenges)
    assert missing == {'task_a::1::attempt_2'}
    methods, _info = build_merges(challenges, primary, secondaries, {}, report)
    assert methods['hole_fill']['task_a'][0]['attempt_1'] == primary['task_a'][0]['attempt_1']
    assert methods['hole_fill']['task_a'][1]['attempt_2'] == [[8]]
    row['attempt_2']['keep'] = True
    with pytest.raises(ValueError, match='contradicts'):
        _MODULE._validate_slot_report(report, primary, challenges)
