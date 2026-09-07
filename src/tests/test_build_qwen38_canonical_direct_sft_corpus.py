import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_qwen38_canonical_direct_sft_corpus as builder  # noqa: E402


SOURCE = ROOT / "eval_out/qwen38_canonical_brevity_redesign_v1_20260902"
SOURCE_REPORT_SHA = "4e1a3a2e9996c1cb6309dfbc1f6a74c81862277d63fba5007929ce6eee09b4ef"
CHALLENGES = ROOT / "data/arc-agi-2_training_challenges.json"
FORBIDDEN = ROOT / "data/arc-agi-2_evaluation_challenges.json"


def real_rows():
    return builder.build_rows(
        source_root=SOURCE,
        challenges=json.loads(CHALLENGES.read_text()),
        forbidden_task_ids=set(json.loads(FORBIDDEN.read_text())),
        validation_fraction=0.20,
        split_seed=20260901,
    )


def test_canonical_source_report_is_complete_and_label_safe():
    report = builder.verify_source(SOURCE, SOURCE_REPORT_SHA)

    assert report["counts"]["canonical_exact_candidates"] == 82
    assert report["counts"]["canonical_verification_failures"] == 0
    assert report["label_safety"]["evaluation_or_holdout_labels_used"] is False


def test_canonical_sft_selection_is_task_disjoint_and_exact():
    rows_by_split, selection = real_rows()
    train = rows_by_split["train"]
    validation = rows_by_split["validation"]

    assert len(selection) == 29
    assert len(train) == 23
    assert len(validation) == 6
    assert {row["task_id"] for row in train}.isdisjoint(
        row["task_id"] for row in validation
    )
    assert all(row["verification"]["solved"] is True for row in train + validation)
    assert all(
        row["verification"].get("infrastructure_error") in (None, False)
        for row in train + validation
    )


def test_each_task_selects_its_shortest_reverified_canonical_candidate():
    rows_by_split, _selection = real_rows()
    selected = {
        row["task_id"]: (
            row["canonical_code_tokens"],
            row["code_chars"],
            row["code_sha256"],
        )
        for row in rows_by_split["train"] + rows_by_split["validation"]
    }
    candidates = builder.load_jsonl(SOURCE / "candidates.jsonl")
    for task_id, chosen in selected.items():
        expected = min(
            (
                row["canonical_code_tokens"],
                row["canonical_chars"],
                row["canonical_sha256"],
            )
            for row in candidates
            if row["task_id"] == task_id and builder.verified_candidate(row)
        )
        assert chosen == expected
