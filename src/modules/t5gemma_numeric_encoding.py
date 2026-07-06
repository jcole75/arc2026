from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .grid_utils import grid_to_nvarc_string, is_grid


def _normalize_traversal(value: Any = None) -> str:
    text = str(value or "row_by_row").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"snake", "snk", "serpentine"}:
        return "snake"
    return "row_by_row"


def grid_to_digits_string(grid: list[list[int]], traversal: Any = "row_by_row") -> str:
    """Encode a grid as newline-separated digit rows (no spaces)."""
    if _normalize_traversal(traversal) == "snake":
        return _digits_grid_to_string(grid, traversal="snake")
    return grid_to_nvarc_string(grid)


def build_digits_holdout_source(
    demo_pairs: list[tuple[str, str]],
    test_input: str,
) -> str:
    parts = [f"{inp}={out}" for inp, out in demo_pairs if inp and out]
    test_input = str(test_input or "").strip()
    if not test_input:
        raise ValueError("test_input is required for digits holdout encoding")
    parts.append(f"{test_input}=")
    return ";".join(parts)


def build_digits_holdout_prompt(task: dict[str, Any]) -> str:
    train_examples = task.get("train", [])
    if not isinstance(train_examples, list):
        train_examples = []

    demo_pairs: list[tuple[str, str]] = []
    for example in train_examples:
        if not isinstance(example, dict):
            continue
        inp_grid = example.get("input")
        out_grid = example.get("output")
        if not is_grid(inp_grid) or not is_grid(out_grid):
            continue
        inp = grid_to_digits_string(inp_grid)
        out = grid_to_digits_string(out_grid)
        if inp and out:
            demo_pairs.append((inp, out))

    test_examples = task.get("test", [])
    if not isinstance(test_examples, list) or not test_examples:
        return "[no_test_data]"
    test_example = test_examples[0]
    if not isinstance(test_example, dict) or not is_grid(test_example.get("input")):
        return "[missing_input]"

    test_input = grid_to_digits_string(test_example["input"])
    if not test_input:
        return "[invalid_grid]"

    if not demo_pairs and len(train_examples) > 0:
        return "[no_valid_train_examples]"

    return build_digits_holdout_source(demo_pairs, test_input)


def build_digits_holdout_target(grid: list[list[int]]) -> str:
    target = grid_to_digits_string(grid)
    return target if target else "[invalid_grid]"


def _parse_digits_grid(text: str) -> list[list[int]] | None:
    rows: list[list[int]] = []
    for raw_row in str(text or "").strip().splitlines():
        row_text = re.sub(r"\s+", "", raw_row)
        if not row_text:
            continue
        if any(ch not in "0123456789" for ch in row_text):
            return None
        rows.append([int(ch) for ch in row_text])
    if not rows:
        return None
    width = len(rows[0])
    if width <= 0 or any(len(row) != width for row in rows):
        return None
    return rows


def _encountered_color_row(text: str) -> str | None:
    grid = _parse_digits_grid(text)
    if grid is None:
        return None
    seen: set[int] = set()
    colors: list[str] = []
    for row in grid:
        for value in row:
            if value not in seen:
                seen.add(value)
                colors.append(str(value))
    return "".join(colors) if colors else None


def _normalize_support_pair_mode(mode: Any) -> str:
    text = str(mode or "original").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "original",
        "none": "original",
        "default": "original",
        "full": "original",
        "all": "original",
        "color": "color_row",
        "colors": "color_row",
        "color_rows": "color_row",
        "real1_color": "real1_color_row",
        "one_real_color_row": "real1_color_row",
        "real2_color": "real2_color_row",
        "two_real_color_row": "real2_color_row",
        "fit_full1_colorrow_half5": "full1_color_row_random_half5",
        "full1_colorrow_half5": "full1_color_row_random_half5",
        "full1_color_row_half5": "full1_color_row_random_half5",
        "full1_color_row_random_half": "full1_color_row_random_half5",
        "real1_colorrow_half5": "full1_color_row_random_half5",
        "real1_color_row_half5": "full1_color_row_random_half5",
        "real1_color_row_random_half5": "full1_color_row_random_half5",
    }
    return aliases.get(text, text)


def _normalize_support_pack_policy(policy: Any) -> str:
    text = str(policy or "none").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "none",
        "off": "none",
        "false": "none",
        "0": "none",
        "default": "none",
        "anchor": "anchor_then_left_trunc",
        "anchor_left_trunc": "anchor_then_left_trunc",
        "anchor_then_trunc": "anchor_then_left_trunc",
        "anchor_then_left_truncate": "anchor_then_left_trunc",
        "anchor_left_truncate": "anchor_then_left_trunc",
        "full_anchor": "anchor_then_left_trunc",
        "one_full_anchor": "anchor_then_left_trunc",
    }
    return aliases.get(text, text)


def _support_pair_limit(value: Any) -> int | None:
    if value in (None, "", -1, "-1"):
        return None
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed >= 0 else None


def _selector_text(selector: Any = None) -> str:
    if selector is None:
        return ""
    try:
        return json.dumps(selector, sort_keys=True, default=str)
    except Exception:
        return repr(selector)


def _selector_digest(selector: Any = None, *, salt: str = "") -> bytes:
    text = _selector_text(selector)
    if salt:
        text = f"{text}|{salt}"
    return hashlib.sha1(text.encode("utf-8")).digest()


def _selector_index(count: int, selector: Any = None, *, salt: str = "") -> int:
    if count <= 0:
        return 0
    digest = _selector_digest(selector, salt=salt)
    return int.from_bytes(digest[:4], byteorder="big", signed=False) % count


def _selector_percent(selector: Any = None, *, salt: str = "") -> int:
    digest = _selector_digest(selector, salt=salt)
    return int.from_bytes(digest[:4], byteorder="big", signed=False) % 100


def _pair_size(pair: tuple[str, str]) -> int:
    return len(str(pair[0] or "")) + len(str(pair[1] or ""))


def _apply_support_pack_policy_to_pairs(
    demo_pairs: list[tuple[str, str]],
    *,
    support_pack_policy: Any = "none",
    support_selector: Any = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    policy = _normalize_support_pack_policy(support_pack_policy)
    if policy in {"none", "original"} or len(demo_pairs) <= 1:
        return list(demo_pairs), {
            "support_pack_policy": policy,
            "support_pack_applied": False,
            "anchor_full_support_index": None,
            "overflow_support_pairs": max(0, len(demo_pairs) - 1),
        }
    if policy != "anchor_then_left_trunc":
        return list(demo_pairs), {
            "support_pack_policy": policy,
            "support_pack_applied": False,
            "anchor_full_support_index": None,
            "overflow_support_pairs": max(0, len(demo_pairs) - 1),
            "unsupported_support_pack_policy": True,
        }

    # Keep one short, complete support pair adjacent to the query input. Any
    # remaining supports stay on the left and can be partially removed by left
    # truncation without damaging the query suffix.
    selector_offset = _selector_index(len(demo_pairs), support_selector, salt="anchor_tie")
    order = list(range(len(demo_pairs)))
    order = order[selector_offset:] + order[:selector_offset]
    anchor_idx = min(order, key=lambda idx: (_pair_size(demo_pairs[idx]), idx))
    packed = [pair for idx, pair in enumerate(demo_pairs) if idx != anchor_idx]
    packed.append(demo_pairs[anchor_idx])
    return packed, {
        "support_pack_policy": policy,
        "support_pack_applied": True,
        "anchor_full_support_index": anchor_idx,
        "anchor_full_support_moved": anchor_idx != len(demo_pairs) - 1,
        "overflow_support_pairs": max(0, len(demo_pairs) - 1),
    }


def _digits_grid_to_string(grid: list[list[int]], traversal: Any = "row_by_row") -> str:
    traversal_name = _normalize_traversal(traversal)
    rows: list[str] = []
    for row_idx, row in enumerate(grid):
        cells = list(row)
        if traversal_name == "snake" and row_idx % 2 == 1:
            cells = list(reversed(cells))
        rows.append("".join(str(int(cell)) for cell in cells))
    return "\n".join(rows)


def _traverse_digits_grid_text(text: str, traversal: Any = "row_by_row") -> str | None:
    grid = _parse_digits_grid(text)
    if grid is None:
        return None
    return _digits_grid_to_string(grid, traversal=traversal)


def _traverse_digits_holdout_prompt(prompt: str, traversal: Any = "row_by_row") -> str | None:
    segments = str(prompt or "").split(";")
    if not segments:
        return None

    transformed_segments: list[str] = []
    for segment in segments:
        if "=" not in segment:
            return None
        left, right = segment.split("=", 1)
        new_left = _traverse_digits_grid_text(left, traversal=traversal)
        if new_left is None:
            return None
        if right.strip():
            new_right = _traverse_digits_grid_text(right, traversal=traversal)
            if new_right is None:
                return None
        else:
            new_right = ""
        transformed_segments.append(f"{new_left}={new_right}")
    return ";".join(transformed_segments)


def apply_digits_holdout_traversal_to_record(
    record: dict[str, Any],
    traversal: Any = "snake",
) -> dict[str, Any] | None:
    """Return a copy of a compact digits-holdout record using the requested grid traversal."""
    traversal_name = _normalize_traversal(traversal)
    if traversal_name == "row_by_row":
        copied = dict(record)
        metadata = dict(copied.get("metadata") or {})
        metadata.setdefault("digits_traversal", "row_by_row")
        copied["metadata"] = metadata
        return copied

    prompt = _traverse_digits_holdout_prompt(str(record.get("prompt") or ""), traversal=traversal_name)
    target = _traverse_digits_grid_text(str(record.get("correct_answer") or ""), traversal=traversal_name)
    if prompt is None or target is None:
        return None

    copied = dict(record)
    copied["prompt"] = prompt
    copied["correct_answer"] = target
    metadata = dict(copied.get("metadata") or {})
    metadata.update(
        {
            "digits_traversal": traversal_name,
            "snake_encoded": True,
            "source_digits_traversal": "row_by_row",
        }
    )
    copied["metadata"] = metadata
    return copied


def _contiguous_half_digits_grid(text: str, axis: str, start_fraction: float) -> str | None:
    grid = _parse_digits_grid(text)
    if grid is None:
        return None
    if axis == "rows":
        length = len(grid)
        if length <= 0:
            return None
        span = max(1, (length + 1) // 2)
        max_start = max(0, length - span)
        start = min(max_start, max(0, int(round(float(start_fraction) * max_start))))
        return _digits_grid_to_string(grid[start : start + span])

    width = len(grid[0]) if grid and grid[0] else 0
    if width <= 0:
        return None
    span = max(1, (width + 1) // 2)
    max_start = max(0, width - span)
    start = min(max_start, max(0, int(round(float(start_fraction) * max_start))))
    return _digits_grid_to_string([row[start : start + span] for row in grid])


def _random_half_digits_pair(
    pair: tuple[str, str],
    selector: Any = None,
) -> tuple[str, str] | None:
    digest = _selector_digest(selector, salt="random_half_window")
    axis = "cols" if digest[0] & 1 else "rows"
    fraction = int.from_bytes(digest[1:5], byteorder="big", signed=False) / float(2**32 - 1)
    inp = _contiguous_half_digits_grid(pair[0], axis, fraction)
    out = _contiguous_half_digits_grid(pair[1], axis, fraction)
    if inp is None or out is None:
        return None
    return inp, out


def _color_row_pair(pair: tuple[str, str]) -> tuple[str, str] | None:
    input_row = _encountered_color_row(pair[0])
    output_row = _encountered_color_row(pair[1])
    if input_row is None or output_row is None:
        return None
    return input_row, output_row


def _full1_color_row_random_half5_pairs(
    demo_pairs: list[tuple[str, str]],
    *,
    support_selector: Any = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    if not demo_pairs:
        return [], {
            "sticky_full_support_right": False,
            "sticky_full_support_index": None,
            "random_half_probability": 0.05,
            "random_half_applied": False,
            "random_half_support_index": None,
        }

    full_idx = _selector_index(len(demo_pairs), support_selector, salt="sticky_full")
    compact_indices = [idx for idx in range(len(demo_pairs)) if idx != full_idx]
    random_half_applies = bool(compact_indices) and _selector_percent(
        support_selector,
        salt="random_half5",
    ) < 5
    random_half_idx = (
        compact_indices[_selector_index(len(compact_indices), support_selector, salt="random_half_idx")]
        if random_half_applies
        else None
    )

    transformed: list[tuple[str, str]] = []
    random_half_applied = False
    for idx in compact_indices:
        pair = demo_pairs[idx]
        if idx == random_half_idx:
            half_pair = _random_half_digits_pair(
                pair,
                {"selector": support_selector, "support_index": idx, "mode": "full1_color_row_random_half5"},
            )
            if half_pair is not None:
                transformed.append(half_pair)
                random_half_applied = True
                continue
        color_pair = _color_row_pair(pair)
        if color_pair is not None:
            transformed.append(color_pair)

    transformed.append(demo_pairs[full_idx])
    return transformed, {
        "sticky_full_support_right": True,
        "sticky_full_support_index": full_idx,
        "random_half_probability": 0.05,
        "random_half_applied": random_half_applied,
        "random_half_support_index": random_half_idx,
    }


def _apply_digits_support_pair_mode(
    demo_pairs: list[tuple[str, str]],
    *,
    support_pair_mode: Any = "original",
    max_support_pairs: Any = None,
    support_selector: Any = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    mode = _normalize_support_pair_mode(support_pair_mode)
    extra_meta: dict[str, Any] = {}
    if mode == "original":
        transformed = list(demo_pairs)
        transformed_flag = False
    elif mode == "zero":
        transformed = []
        transformed_flag = True
    elif mode == "full1_color_row_random_half5":
        transformed, extra_meta = _full1_color_row_random_half5_pairs(
            demo_pairs,
            support_selector=support_selector,
        )
        transformed_flag = True
    else:
        keep_real_count = 0
        base_mode = mode
        real_match = re.fullmatch(r"real(\d+)_color_row", mode)
        if real_match:
            keep_real_count = max(0, int(real_match.group(1)))
            base_mode = "color_row"

        if base_mode != "color_row":
            transformed = list(demo_pairs)
            transformed_flag = False
        else:
            transformed = list(demo_pairs[:keep_real_count])
            for input_text, output_text in demo_pairs[keep_real_count:]:
                input_row = _encountered_color_row(input_text)
                output_row = _encountered_color_row(output_text)
                if input_row is None or output_row is None:
                    continue
                transformed.append((input_row, output_row))
            transformed_flag = True

    limit = _support_pair_limit(max_support_pairs)
    dropped = 0
    if limit is not None and len(transformed) > limit:
        dropped = len(transformed) - limit
        if extra_meta.get("sticky_full_support_right") and limit > 0:
            transformed = transformed[: limit - 1] + transformed[-1:]
        else:
            transformed = transformed[:limit]

    return transformed, {
        "support_pair_mode": mode,
        "support_pair_transformed": transformed_flag,
        "source_support_pairs": len(demo_pairs),
        "final_support_pairs": len(transformed),
        "dropped_support_pairs": dropped,
        **extra_meta,
    }


def _messages_to_pairs(messages: Any) -> list[tuple[str, str]] | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None

    pairs: list[tuple[str, str]] = []
    idx = 0
    while idx + 1 < len(messages):
        user_msg = messages[idx]
        assistant_msg = messages[idx + 1]
        idx += 2
        if not isinstance(user_msg, dict) or not isinstance(assistant_msg, dict):
            return None
        if str(user_msg.get("role") or "").strip().lower() != "user":
            return None
        if str(assistant_msg.get("role") or "").strip().lower() != "assistant":
            return None
        prompt_part = str(user_msg.get("content") or "").strip()
        answer_part = str(assistant_msg.get("content") or "").strip()
        if not prompt_part or not answer_part:
            return None
        pairs.append((prompt_part, answer_part))

    return pairs if pairs else None


def _holdout_count(value: Any, pair_count: int) -> int:
    if value in (None, ""):
        return 1
    if isinstance(value, str) and value.strip().lower() in {"all", "loo", "leave_one_out", "leave-one-out"}:
        return pair_count
    try:
        parsed = int(value)
    except Exception:
        return 1
    if parsed < 0:
        return pair_count
    return max(1, min(parsed, pair_count))


def _select_holdout_indices(pair_count: int, holdouts_per_row: Any, holdout_strategy: Any) -> list[int]:
    if pair_count <= 0:
        return []

    strategy = str(holdout_strategy or "last").strip().lower().replace("-", "_")
    count = _holdout_count(holdouts_per_row, pair_count)
    if strategy in {"all", "loo", "leave_one_out"}:
        count = pair_count
    if count >= pair_count:
        return list(range(pair_count))
    if strategy == "first":
        return list(range(count))
    if strategy in {"even", "spread", "spaced"}:
        if count == 1:
            return [pair_count - 1]
        raw = [round(i * (pair_count - 1) / (count - 1)) for i in range(count)]
        indices: list[int] = []
        for idx in raw:
            idx = max(0, min(pair_count - 1, int(idx)))
            if idx not in indices:
                indices.append(idx)
        fill = pair_count - 1
        while len(indices) < count and fill >= 0:
            if fill not in indices:
                indices.append(fill)
            fill -= 1
        return sorted(indices[:count])
    return list(range(pair_count - count, pair_count))


def _build_holdout_record_from_pairs(
    pairs: list[tuple[str, str]],
    *,
    holdout_index: int,
    support_order_variant: int = 0,
    support_pair_mode: Any = "original",
    support_pack_policy: Any = "none",
    max_support_pairs: Any = None,
    group_key: Any = None,
) -> dict[str, Any] | None:
    if not pairs or holdout_index < 0 or holdout_index >= len(pairs):
        return None

    demo_pairs = [pair for idx, pair in enumerate(pairs) if idx != holdout_index]
    test_input, test_output = pairs[holdout_index]
    support_selector = {
        "group_key": group_key,
        "holdout_index": holdout_index,
        "support_pair_mode": _normalize_support_pair_mode(support_pair_mode),
    }
    demo_pairs, support_meta = _apply_digits_support_pair_mode(
        demo_pairs,
        support_pair_mode=support_pair_mode,
        max_support_pairs=max_support_pairs,
        support_selector=support_selector,
    )
    support_order_variant = max(0, int(support_order_variant or 0))
    if support_order_variant and len(demo_pairs) > 1:
        if support_meta.get("sticky_full_support_right"):
            prefix = demo_pairs[:-1]
            if len(prefix) > 1:
                count = len(prefix)
                offset = support_order_variant % count
                prefix = prefix[offset:] + prefix[:offset]
                if (support_order_variant // count) % 2:
                    prefix = list(reversed(prefix))
            demo_pairs = prefix + demo_pairs[-1:]
        else:
            count = len(demo_pairs)
            offset = support_order_variant % count
            demo_pairs = demo_pairs[offset:] + demo_pairs[:offset]
            if (support_order_variant // count) % 2:
                demo_pairs = list(reversed(demo_pairs))
    demo_pairs, pack_meta = _apply_support_pack_policy_to_pairs(
        demo_pairs,
        support_pack_policy=support_pack_policy,
        support_selector={
            **support_selector,
            "support_order_variant": support_order_variant,
        },
    )
    try:
        prompt = build_digits_holdout_source(demo_pairs, test_input)
    except ValueError:
        return None

    normalized_group_key = str(group_key or "").strip()
    return {
        "prompt": prompt,
        "correct_answer": test_output,
        **({"ttt_group_key": normalized_group_key} if normalized_group_key else {}),
        "metadata": {
            "source": "nvarc_messages",
            "num_pairs": len(pairs),
            "holdout_index": holdout_index,
            "support_order_variant": support_order_variant,
            **({"ttt_group_key": normalized_group_key} if normalized_group_key else {}),
            **support_meta,
            **pack_meta,
        },
    }


def pairs_to_holdout_records(
    pairs: list[tuple[str, str]],
    *,
    support_pair_mode: Any = "original",
    support_pack_policy: Any = "none",
    max_support_pairs: Any = None,
    holdouts_per_row: Any = 1,
    holdout_strategy: Any = "last",
    support_reorders_per_holdout: Any = 1,
    group_key: Any = None,
) -> list[dict[str, Any]]:
    if not pairs:
        return []

    try:
        reorder_count = int(support_reorders_per_holdout)
    except Exception:
        reorder_count = 1
    reorder_count = max(1, reorder_count)

    records: list[dict[str, Any]] = []
    for holdout_index in _select_holdout_indices(len(pairs), holdouts_per_row, holdout_strategy):
        for variant in range(reorder_count):
            record = _build_holdout_record_from_pairs(
                pairs,
                holdout_index=holdout_index,
                support_order_variant=variant,
                support_pair_mode=support_pair_mode,
                support_pack_policy=support_pack_policy,
                max_support_pairs=max_support_pairs,
                group_key=group_key,
            )
            if record is not None:
                records.append(record)
    return records


def messages_to_holdout_records(
    messages: Any,
    *,
    support_pair_mode: Any = "original",
    support_pack_policy: Any = "none",
    max_support_pairs: Any = None,
    holdouts_per_row: Any = 1,
    holdout_strategy: Any = "last",
    support_reorders_per_holdout: Any = 1,
    group_key: Any = None,
) -> list[dict[str, Any]]:
    pairs = _messages_to_pairs(messages)
    if not pairs:
        return []
    return pairs_to_holdout_records(
        pairs,
        support_pair_mode=support_pair_mode,
        support_pack_policy=support_pack_policy,
        max_support_pairs=max_support_pairs,
        holdouts_per_row=holdouts_per_row,
        holdout_strategy=holdout_strategy,
        support_reorders_per_holdout=support_reorders_per_holdout,
        group_key=group_key,
    )


def messages_to_holdout_record(
    messages: Any,
    *,
    support_pair_mode: Any = "original",
    support_pack_policy: Any = "none",
    max_support_pairs: Any = None,
) -> dict[str, Any] | None:
    records = messages_to_holdout_records(
        messages,
        support_pair_mode=support_pair_mode,
        support_pack_policy=support_pack_policy,
        max_support_pairs=max_support_pairs,
        holdouts_per_row=1,
        holdout_strategy="last",
    )
    return records[0] if records else None
