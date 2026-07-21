from src.modules.inference_worker import _assemble_predictions
from src.modules.legacy_output_metadata import (
    build_legacy_token_confidence_sidecar,
    extract_legacy_output_metadata,
    legacy_metadata_consistency_score,
    rank_texts_by_legacy_metadata,
)


class _CharacterTokenizer:
    all_special_ids = [0]

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        del add_special_tokens
        offsets = [(index, index + 1) for index, value in enumerate(text) if not value.isspace()]
        ids = [ord(text[start]) for start, _end in offsets]
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def test_extract_exact_legacy_prefix():
    metadata = extract_legacy_output_metadata("7 2 3 012 012 210.")

    assert metadata["parse_ok"] is True
    assert metadata["strict_match"] is True
    assert metadata["emitted"] == {
        "serialized_size": 7,
        "height": 2,
        "width": 3,
        "palette_order": "012",
    }
    assert all(metadata["checks"].values())


def test_extract_detects_every_redundant_field_mismatch():
    metadata = extract_legacy_output_metadata("99 3 2 20 012 210.")

    assert metadata["parse_ok"] is True
    assert metadata["strict_match"] is False
    assert metadata["mismatch_count"] == 4
    assert metadata["checks"]["size_body"] is False
    assert metadata["checks"]["height"] is False
    assert metadata["checks"]["width"] is False
    assert metadata["checks"]["palette_order"] is False


def test_metadata_exposes_short_row_that_grid_parser_can_pad():
    metadata = extract_legacy_output_metadata("7 2 3 012 012 21.")

    assert metadata["observed"]["row_lengths"] == [3, 2]
    assert metadata["checks"]["rectangular"] is False
    assert metadata["checks"]["width"] is False


def test_rank_is_soft_and_hard_filter_has_nonempty_fallback():
    bad = "99 3 2 20 012 210."
    good = "7 2 3 012 012 210."
    malformed = "not metadata"

    assert rank_texts_by_legacy_metadata([bad, good, malformed])[0] == good
    assert rank_texts_by_legacy_metadata([bad, good], hard_filter=True) == [good]
    assert rank_texts_by_legacy_metadata([bad, malformed], hard_filter=True)
    assert legacy_metadata_consistency_score(extract_legacy_output_metadata(malformed)) == float("-inf")


def test_inference_assembly_can_rerank_and_marks_sidecar_capture():
    bad = "99 3 2 20 012 210."
    good = "7 2 3 012 012 210."
    registry = [
        {
            "base_key": "task_0",
            "out_index": 0,
            "prompt": "prompt",
            "decoder": {},
            "query_input": [[0]],
        }
    ]

    assembled = _assemble_predictions(
        registry,
        {("task_0", 0): [bad, good]},
        {
            "legacy_output_metadata": {
                "enabled": True,
                "rerank_enabled": True,
                "hard_filter": False,
            }
        },
    )

    assert assembled["task_0"][0]["texts"] == [good, bad]
    assert assembled["task_0"][0]["legacy_output_metadata_enabled"] is True


def test_token_confidence_sidecar_keeps_tokens_and_summarizes_prefix_and_body():
    text = "7 2 3 012 012 210."
    tokenizer = _CharacterTokenizer()
    visible_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    token_ids = visible_ids + [0]
    token_logprobs = [-0.1] * len(visible_ids) + [-0.01]

    sidecar = build_legacy_token_confidence_sidecar(
        text,
        token_ids,
        token_logprobs,
        tokenizer,
        sequence_score=-0.2,
        generation_index=1,
        beam_rank=2,
    )

    assert sidecar["available"] is True
    assert sidecar["alignment_ok"] is True
    assert sidecar["token_ids"] == token_ids
    assert sidecar["token_logprobs"] == token_logprobs
    assert sidecar["regions"]["prefix"]["token_count"] == 6
    assert sidecar["regions"]["body"]["token_count"] == 6
    assert sidecar["regions"]["terminator"]["token_count"] == 1
    assert sidecar["sequence_score"] == -0.2
