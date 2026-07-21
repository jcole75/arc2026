"""Parse and score the redundant metadata prefix used by legacy ARC targets.

Legacy CodeT5 targets have the form::

    <serialized-size> <height> <width> <first-seen-colors> <row> ... .

The normal grid parser intentionally ignores the first four fields.  This
module keeps them as a JSON-serializable sidecar so consistency policies can
be evaluated after generation without rerunning the model.
"""

from __future__ import annotations

import math
import re
from typing import Any


_SENTINELS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>")
_LETTER_TO_DIGIT = str.maketrans(
    "abcdefghijABCDEFGHIJ",
    "01234567890123456789",
)


def _clean_legacy_text(text: Any) -> str:
    value = "" if text is None else str(text)
    for sentinel in _SENTINELS:
        if sentinel in value:
            value = value.split(sentinel, 1)[0]
    return value.translate(_LETTER_TO_DIGIT).replace("\r\n", "\n").replace("\r", "\n")


def _first_seen_colors(rows: list[str]) -> str:
    seen: list[str] = []
    for row in rows:
        for value in row:
            if value not in seen:
                seen.append(value)
    return "".join(seen)


def extract_legacy_output_metadata(text: Any) -> dict[str, Any]:
    """Return emitted metadata, observed body properties, and match checks.

    The result contains only JSON-native values.  ``parse_ok`` means the four
    prefix fields were recognizable; it does not require that they agree with
    the emitted rows.
    """

    cleaned = _clean_legacy_text(text)
    before_period, separator, _tail = cleaned.partition(".")
    normalized = re.sub(r"\s+", " ", before_period).strip()
    fields = normalized.split(" ") if normalized else []
    result: dict[str, Any] = {
        "format": "legacy",
        "parse_ok": False,
        "strict_match": False,
        "mismatch_count": None,
        "match_fraction": None,
        "terminator_present": bool(separator),
        "emitted": None,
        "observed": None,
        "checks": {},
    }
    if len(fields) < 4:
        return result

    size_s, height_s, width_s, palette_s, *body_fields = fields
    if not (size_s.isdigit() and height_s.isdigit() and width_s.isdigit()):
        return result
    if not palette_s.isdigit() or not palette_s or len(set(palette_s)) != len(palette_s):
        return result

    rows = [field for field in body_fields if re.fullmatch(r"[0-9]+", field)]
    emitted_size = int(size_s)
    emitted_height = int(height_s)
    emitted_width = int(width_s)
    row_lengths = [len(row) for row in rows]
    rectangular = bool(rows) and len(set(row_lengths)) == 1
    observed_width = row_lengths[0] if rectangular else None
    observed_size = sum(row_lengths) + max(0, len(rows) - 1)
    observed_palette = _first_seen_colors(rows)

    checks = {
        "size_formula": emitted_size == emitted_width * emitted_height + emitted_height - 1,
        "size_body": emitted_size == observed_size,
        "height": emitted_height == len(rows),
        "width": bool(rows) and all(length == emitted_width for length in row_lengths),
        "rectangular": rectangular,
        "palette_order": palette_s == observed_palette,
        "palette_set": set(palette_s) == set(observed_palette),
    }
    primary_names = ("size_body", "height", "width", "palette_order")
    primary_matches = sum(bool(checks[name]) for name in primary_names)
    mismatch_count = len(primary_names) - primary_matches

    result.update(
        {
            "parse_ok": True,
            "strict_match": mismatch_count == 0,
            "mismatch_count": mismatch_count,
            "match_fraction": primary_matches / len(primary_names),
            "emitted": {
                "serialized_size": emitted_size,
                "height": emitted_height,
                "width": emitted_width,
                "palette_order": palette_s,
            },
            "observed": {
                "serialized_size": observed_size,
                "height": len(rows),
                "width": observed_width,
                "row_lengths": row_lengths,
                "palette_order": observed_palette,
            },
            "checks": checks,
        }
    )
    return result


def _legacy_region_spans(text: str) -> dict[str, tuple[int, int]]:
    """Return character spans for the four legacy fields and grid body."""

    terminator = text.find(".")
    content_end = len(text) if terminator < 0 else terminator
    fields = list(re.finditer(r"\S+", text[:content_end]))
    names = ("serialized_size", "height", "width", "palette")
    spans = {
        name: (match.start(), match.end())
        for name, match in zip(names, fields[:4], strict=False)
    }
    if len(fields) >= 4:
        spans["prefix"] = (fields[0].start(), fields[3].end())
        body_start = fields[4].start() if len(fields) >= 5 else fields[3].end()
        spans["body"] = (body_start, content_end)
    if terminator >= 0:
        spans["terminator"] = (terminator, terminator + 1)
    return spans


def _confidence_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "token_count": 0,
            "sum_logprob": None,
            "avg_logprob": None,
            "min_logprob": None,
            "p10_logprob": None,
            "geomean_probability": None,
        }
    ordered = sorted(float(value) for value in values)
    p10_index = max(0, min(len(ordered) - 1, int(math.floor(0.1 * (len(ordered) - 1)))))
    total = sum(ordered)
    average = total / len(ordered)
    return {
        "token_count": len(ordered),
        "sum_logprob": total,
        "avg_logprob": average,
        "min_logprob": ordered[0],
        "p10_logprob": ordered[p10_index],
        "geomean_probability": math.exp(average),
    }


def build_legacy_token_confidence_sidecar(
    text: Any,
    token_ids: list[int],
    token_logprobs: list[float],
    tokenizer: Any,
    *,
    sequence_score: float | None = None,
    generation_index: int | None = None,
    beam_rank: int | None = None,
) -> dict[str, Any]:
    """Build a lossless per-token confidence sidecar plus region summaries.

    The compact arrays retain enough information to try new confidence
    policies after inference.  Region labels are derived by re-tokenizing the
    decoded text with offsets; ``alignment_ok`` is false rather than guessing
    when that tokenization does not exactly match the generated token IDs.
    """

    raw_text = "" if text is None else str(text)
    count = min(len(token_ids), len(token_logprobs))
    ids = [int(value) for value in token_ids[:count]]
    logprobs = [float(value) for value in token_logprobs[:count]]
    special_ids = {int(value) for value in (getattr(tokenizer, "all_special_ids", None) or [])}
    visible_positions = [index for index, token_id in enumerate(ids) if token_id not in special_ids]
    visible_ids = [ids[index] for index in visible_positions]

    offsets: list[tuple[int, int]] = []
    reencoded_ids: list[int] = []
    backend_model = getattr(getattr(tokenizer, "backend_tokenizer", None), "model", None)
    original_dropout = getattr(backend_model, "dropout", None)
    try:
        # Output-token alignment must be deterministic even when prompt-side
        # tokenizer dropout is enabled for AIRV diversity.
        if backend_model is not None and original_dropout is not None:
            backend_model.dropout = 0.0
        encoded = tokenizer(
            raw_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        reencoded_ids = [int(value) for value in encoded.get("input_ids", [])]
        offsets = [(int(start), int(end)) for start, end in encoded.get("offset_mapping", [])]
    except Exception:
        offsets = []
        reencoded_ids = []
    finally:
        if backend_model is not None and original_dropout is not None:
            backend_model.dropout = original_dropout

    generated_offsets: list[tuple[int, int]] = []
    generated_pieces: list[str] = []
    cursor = 0
    try:
        for token_id in visible_ids:
            piece = tokenizer.decode(
                [token_id],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            piece = str(piece)
            generated_pieces.append(piece)
            generated_offsets.append((cursor, cursor + len(piece)))
            cursor += len(piece)
    except Exception:
        generated_pieces = []
        generated_offsets = []

    if "".join(generated_pieces) == raw_text and len(generated_offsets) == len(visible_ids):
        offsets = generated_offsets
        alignment_ok = True
    else:
        alignment_ok = reencoded_ids == visible_ids and len(offsets) == len(visible_ids)
    spans = _legacy_region_spans(raw_text)
    token_offsets: list[list[int] | None] = [None] * count
    token_regions = ["special" if token_id in special_ids else "unaligned" for token_id in ids]

    def region_for_offset(start: int, end: int) -> str:
        best_name = "other"
        best_overlap = 0
        for name in ("serialized_size", "height", "width", "palette", "body", "terminator"):
            span = spans.get(name)
            if span is None:
                continue
            overlap = max(0, min(end, span[1]) - max(start, span[0]))
            if overlap > best_overlap:
                best_name = name
                best_overlap = overlap
        if best_overlap == 0 and spans.get("prefix") and start < spans["prefix"][1]:
            return "prefix_separator"
        return best_name

    if alignment_ok:
        for generated_position, offset in zip(visible_positions, offsets, strict=True):
            token_offsets[generated_position] = [offset[0], offset[1]]
            token_regions[generated_position] = region_for_offset(*offset)

    region_values: dict[str, list[float]] = {"all": []}
    for logprob, region in zip(logprobs, token_regions, strict=True):
        if region == "special":
            continue
        region_values["all"].append(logprob)
        region_values.setdefault(region, []).append(logprob)
        if region in {"serialized_size", "height", "width", "palette", "prefix_separator"}:
            region_values.setdefault("prefix", []).append(logprob)

    summaries = {
        name: _confidence_summary(region_values.get(name, []))
        for name in (
            "all",
            "prefix",
            "serialized_size",
            "height",
            "width",
            "palette",
            "body",
            "terminator",
        )
    }
    prefix_avg = summaries["prefix"]["avg_logprob"]
    body_avg = summaries["body"]["avg_logprob"]
    return {
        "available": bool(logprobs),
        "alignment_ok": alignment_ok,
        "sequence_score": None if sequence_score is None else float(sequence_score),
        "generation_index": generation_index,
        "beam_rank": beam_rank,
        "token_ids": ids,
        "token_logprobs": logprobs,
        "token_offsets": token_offsets,
        "token_regions": token_regions,
        "regions": summaries,
        "prefix_minus_body_avg_logprob": (
            None if prefix_avg is None or body_avg is None else float(prefix_avg) - float(body_avg)
        ),
    }


def legacy_metadata_consistency_score(
    metadata: dict[str, Any] | None,
    weights: dict[str, float] | None = None,
) -> float:
    """Score prefix/body agreement; larger is better.

    Missing or malformed metadata receives ``-inf`` so callers can put it at
    the tail while retaining it as a fallback.
    """

    if not isinstance(metadata, dict) or not metadata.get("parse_ok"):
        return -math.inf
    checks = metadata.get("checks") or {}
    resolved = {
        "size": 1.0,
        "height": 2.0,
        "width": 2.0,
        "palette_order": 1.0,
        "palette_set": 0.5,
        "rectangular": 1.0,
        **(weights or {}),
    }
    mapping = {
        "size": "size_body",
        "height": "height",
        "width": "width",
        "palette_order": "palette_order",
        "palette_set": "palette_set",
        "rectangular": "rectangular",
    }
    score = 0.0
    for weight_name, check_name in mapping.items():
        weight = float(resolved.get(weight_name, 0.0) or 0.0)
        score += weight if bool(checks.get(check_name)) else -weight
    return score


def rank_texts_by_legacy_metadata(
    texts: list[str],
    *,
    weights: dict[str, float] | None = None,
    hard_filter: bool = False,
) -> list[str]:
    """Stable-rank decoded strings by prefix consistency.

    ``hard_filter`` is safe against emptying the candidate set: when no strict
    match exists, the soft order is returned unchanged.
    """

    records = [
        (index, text, extract_legacy_output_metadata(text))
        for index, text in enumerate(texts)
    ]
    soft = sorted(
        records,
        key=lambda item: (
            legacy_metadata_consistency_score(item[2], weights),
            -item[0],
        ),
        reverse=True,
    )
    if hard_filter:
        strict = [item for item in soft if item[2].get("strict_match")]
        if strict:
            soft = strict
    return [text for _index, text, _metadata in soft]
