"""
Span-corruption refinement utilities shared across inference, post-vote refinement,
and offline evaluation. Based on the standalone refinement prototype in refine_test.py,
simplified for batch operation against existing model outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from .grid_utils import grid_to_string, is_grid, output_prefix, output_to_grid


@dataclass
class SpanCorruptionRefineSettings:
    steps: int = 8
    min_mask_pct: float = 60.0
    max_mask_pct: float = 60.0
    schedule: str = "cosine"
    mean_span_len: int = 1
    protect_header: bool = True
    answer_only: bool = True
    place_tag_after_prefix: bool = True
    use_time_tag: bool = True
    timestep_prefix: str = "diff_t="
    retry_p_factor: float = 0.5
    retry_p_floor: float = 0.08
    max_gen_tokens_default: int = 600
    batch_size: int = 8
    debug: bool = False
    show_raw_generations: bool = False
    top_k: int = 1
    max_input_length: int = 2048
    truncate_debug_chars: int = 240


@dataclass
class _RefineItem:
    prompt: str
    prompt_clean: str
    header_hint: str
    current_answer: str
    current_grid: Optional[List[List[int]]]
    dyn_max_new: int
    target_grid: Optional[List[List[int]]]
    history: List[Dict[str, Any]] = field(default_factory=list)


# ==============================================================================
# Helpers
# ==============================================================================
def _chunked(iterable: Iterable[Any], n: int) -> Iterable[List[Any]]:
    chunk: List[Any] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _SCR_mask_prob_train_aligned(t: int, T: int, lo_pct: float, hi_pct: float, sched: str = "cosine") -> float:
    lo, hi = float(lo_pct) / 100.0, float(hi_pct) / 100.0
    if T <= 1:
        return lo
    tau = max(0.0, min(1.0, (t - 1) / (T - 1)))
    s = sched.lower()
    if s == "cosine":
        x = 0.5 * (1.0 - math.cos(math.pi * tau))
    elif s == "sqrt":
        x = math.sqrt(tau)
    else:
        x = tau
    return lo + (hi - lo) * x


def span_corrupt_text_tokenlevel(
    text: str,
    tokenizer,
    mean_len: int,
    prob: float,
    *,
    rng: np.random.Generator | np.random.RandomState | None = None,
) -> str:
    tokens = tokenizer.tokenize(text)
    if not tokens:
        return text
    n = len(tokens)
    target = int(n * prob)
    if target <= 0:
        return text

    rng = rng or np.random
    mask = np.zeros(n, dtype=bool)
    spans: List[Tuple[int, int]] = []
    attempts = 0

    while mask.sum() < target and attempts < 4 * n:
        attempts += 1
        span_len = max(1, min(rng.poisson(mean_len), max(1, n // 2)))
        conv = np.convolve((~mask).astype(int), np.ones(span_len, dtype=int), mode="valid")
        starts = np.where(conv == span_len)[0]
        if starts.size == 0:
            break
        s = int(rng.choice(starts))
        e = s + span_len
        mask[s:e] = True
        spans.append((s, e))

    if not spans:
        return text

    spans.sort()
    corrupted, last = [], 0
    for i, (s, e) in enumerate(spans):
        corrupted.extend(tokens[last:s])
        corrupted.append(f"<extra_id_{i}>")
        last = e
    corrupted.extend(tokens[last:])
    return tokenizer.convert_tokens_to_string(corrupted)


def split_header_and_body(text: str, num_header_ints: int = 4) -> Tuple[str, str, bool]:
    if not isinstance(text, str):
        return "", text if isinstance(text, str) else str(text), False
    toks = text.strip().split()
    ints = []
    i = 0
    while i < len(toks) and len(ints) < num_header_ints:
        try:
            int(toks[i])
            ints.append(toks[i])
            i += 1
        except Exception:
            break
    if len(ints) == num_header_ints:
        return " ".join(ints), " ".join(toks[i:]), True
    return "", text.strip(), False


def _build_answer_from_grid(grid: List[List[int]], header_hint: str) -> str:
    body = grid_to_string(grid)
    return f"{header_hint} {body}".strip() if header_hint else body


def _count_grid_differences(grid_a: Optional[List[List[int]]], grid_b: Optional[List[List[int]]]) -> Optional[int]:
    if not (is_grid(grid_a) and is_grid(grid_b)):
        return None
    rows = max(len(grid_a), len(grid_b))
    cols_a = len(grid_a[0]) if grid_a else 0
    cols_b = len(grid_b[0]) if grid_b else 0
    cols = max(cols_a, cols_b)
    diff = 0
    for r in range(rows):
        for c in range(cols):
            va = grid_a[r][c] if r < len(grid_a) and c < len(grid_a[r]) else None
            vb = grid_b[r][c] if r < len(grid_b) and c < len(grid_b[r]) else None
            if va != vb:
                diff += 1
    return diff


def _parse_model_output(raw_text: str) -> Tuple[str, Optional[List[List[int]]], bool]:
    if not isinstance(raw_text, str):
        raw_text = str(raw_text)
    candidates: List[str] = []

    strict = _extract_answer_segment_strict(raw_text)
    if strict:
        candidates.append(strict)

    lowered = raw_text.lower()
    if "toutput1" in lowered:
        idx = lowered.find("toutput1")
        tail = raw_text[idx + len("toutput1") :].strip()
        if tail:
            candidates.append(tail)
            candidates.append(tail.split(".", 1)[0].strip())

    flattened = raw_text.replace("\n", " ").strip()
    if flattened:
        candidates.append(flattened)
    raw_strip = raw_text.strip()
    if raw_strip:
        candidates.append(raw_strip)

    seen: set[str] = set()
    for cand in candidates:
        cand = cand.strip()
        if not cand or cand in seen:
            continue
        seen.add(cand)
        grid = output_to_grid(cand)
        if is_grid(grid):
            return cand, grid, True

    fallback = strict if strict else raw_strip
    grid = output_to_grid(fallback) if fallback else None
    return fallback or "", grid if is_grid(grid) else None, bool(is_grid(grid))


def _extract_answer_segment_strict(full_text: str) -> str:
    if not isinstance(full_text, str):
        return ""
    try:
        import re

        m = re.search(r"\btoutput1\s+((?:\d+\s+){4}[0-9\s]+)", full_text)
        if m:
            return m.group(1).strip()
        m2 = re.search(r"(?:^|[^a-zA-Z0-9])toutput1\s+(.+)", full_text, flags=re.S)
        if m2:
            return m2.group(1).split(".")[0].strip()
    except Exception:
        return full_text.strip()
    return full_text.strip()


def _estimate_token_budget(grid: Optional[List[List[int]]], default: int) -> int:
    if not is_grid(grid):
        return default
    arr = np.asarray(grid, dtype=int)
    cells = int(arr.size)
    return max(default, cells + 64)


def _prepare_refine_items(
    prompts: List[str],
    drafts: List[List[str]],
    target_grids: Optional[List[Optional[List[List[int]]]]],
    settings: SpanCorruptionRefineSettings,
) -> Tuple[List[_RefineItem], Dict[Tuple[int, int], int], List[int], List[bool]]:
    items: List[_RefineItem] = []
    index_map: Dict[Tuple[int, int], int] = {}
    if target_grids is None:
        target_iter: list[Optional[List[List[int]]]] = [None] * len(prompts)
    else:
        target_iter = list(target_grids)
        if len(target_iter) < len(prompts):
            target_iter.extend([None] * (len(prompts) - len(target_iter)))
    item_to_prompt: List[int] = []
    item_is_primary: List[bool] = []
    for prompt_idx, (prompt, outputs) in enumerate(zip(prompts, drafts, strict=False)):
        if not outputs:
            continue
        prompt_clean = prompt.strip()
        target_grid = None
        if target_iter and prompt_idx < len(target_iter):
            candidate_target = target_iter[prompt_idx]
            if is_grid(candidate_target):
                target_grid = candidate_target
        limit = min(settings.top_k, len(outputs))
        for cand_idx in range(limit):
            raw_text = outputs[cand_idx]
            answer_text, grid_val, parsed = _parse_model_output(raw_text)
            header_hint, _, has_hdr = split_header_and_body(answer_text)
            dyn_max = _estimate_token_budget(grid_val if parsed else None, settings.max_gen_tokens_default)
            item = _RefineItem(
                prompt=prompt,
                prompt_clean=prompt_clean,
                header_hint=header_hint if has_hdr else "",
                current_answer=answer_text,
                current_grid=grid_val if parsed else None,
                dyn_max_new=dyn_max,
                target_grid=target_grid if is_grid(target_grid) else None,
                history=[],
            )
            idx = len(items)
            index_map[(prompt_idx, cand_idx)] = idx
            item_to_prompt.append(prompt_idx)
            item_is_primary.append(cand_idx == 0)
            items.append(item)
    return items, index_map, item_to_prompt, item_is_primary


def _build_denoise_prompt(
    item: _RefineItem,
    tokenizer,
    corruption_p: float,
    t_eff: int,
    settings: SpanCorruptionRefineSettings,
    tag_note: str = "",
) -> str:
    current_answer = item.current_answer.strip()
    if settings.protect_header:
        hdr, body, has_hdr = split_header_and_body(current_answer)
        to_corrupt = body if has_hdr else current_answer
        corrupted = span_corrupt_text_tokenlevel(to_corrupt, tokenizer, settings.mean_span_len, corruption_p)
        if has_hdr:
            corrupted = f"{hdr} {corrupted}".strip()
    else:
        corrupted = span_corrupt_text_tokenlevel(current_answer, tokenizer, settings.mean_span_len, corruption_p)

    if settings.use_time_tag:
        tag = f"{settings.timestep_prefix}{t_eff:03d} p={corruption_p:.3f}:"
        if tag_note:
            tag = f"{tag} {tag_note}"
        base_prompt = item.prompt_clean if settings.answer_only else item.prompt
        return f"{tag} {base_prompt} {corrupted}".strip()
    base_prompt = item.prompt_clean if settings.answer_only else item.prompt
    return f"{base_prompt} {corrupted}".strip()


def _batched_generate(
    model,
    tokenizer,
    device,
    prompts: List[str],
    generation_kwargs: Dict[str, Any],
    *,
    max_new_tokens: int,
    max_input_length: int,
    batch_size: int,
) -> List[str]:
    outputs: List[str] = []
    if batch_size <= 0:
        batch_size = len(prompts) or 1
    kwargs = dict(generation_kwargs)
    kwargs["max_new_tokens"] = max_new_tokens
    kwargs.setdefault("num_return_sequences", 1)
    kwargs.setdefault("pad_token_id", tokenizer.pad_token_id)
    kwargs.setdefault("eos_token_id", tokenizer.eos_token_id)

    for chunk in _chunked(prompts, batch_size):
        enc = tokenizer(
            list(chunk),
            max_length=max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            generated = model.generate(**enc, **kwargs)
        sequences = generated.sequences if hasattr(generated, "sequences") else generated
        decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        outputs.extend(decoded)
    return outputs


def _update_item_with_candidate(
    item: _RefineItem,
    candidate_text: str,
    settings: SpanCorruptionRefineSettings,
    step: int,
) -> tuple[bool, bool, int, int]:
    answer_text, grid_val, parsed = _parse_model_output(candidate_text)
    if not parsed or grid_val is None:
        return False, False, 0, 0
    prev_grid = item.current_grid if is_grid(item.current_grid) else None
    prev_error = None
    diff_count = 0
    improvement = 0
    target_grid = item.target_grid if is_grid(item.target_grid) else None
    if prev_grid is not None:
        diff_val = _count_grid_differences(prev_grid, grid_val)
        if diff_val is not None:
            diff_count = diff_val
    if target_grid is not None and prev_grid is not None:
        prev_error = _count_grid_differences(prev_grid, target_grid)
    new_error = _count_grid_differences(grid_val, target_grid) if target_grid is not None else None
    if prev_error is not None and new_error is not None:
        improvement = prev_error - new_error

    new_header, _, has_hdr = split_header_and_body(answer_text)
    if has_hdr:
        item.header_hint = new_header
    rebuilt = _build_answer_from_grid(grid_val, item.header_hint)
    changed = rebuilt != item.current_answer
    item.current_answer = rebuilt
    item.current_grid = grid_val
    item.dyn_max_new = _estimate_token_budget(grid_val, settings.max_gen_tokens_default)
    item.history.append(
        {
            "step": step,
            "step_answer": rebuilt,
            "grid": grid_val,
            "changed": changed,
        }
    )
    return True, changed, diff_count, improvement


def refine_span_corruption_batch(
    model,
    tokenizer,
    device,
    prompts: List[str],
    drafts: List[List[str]],
    *,
    settings: SpanCorruptionRefineSettings,
    generation_kwargs: Dict[str, Any],
    target_grids: Optional[List[Optional[List[List[int]]]]] = None,
) -> Tuple[List[List[str]], List[str] | None]:
    if not prompts or not drafts or settings.steps <= 0 or settings.top_k <= 0:
        return drafts, None

    items, index_map, item_to_prompt, item_is_primary = _prepare_refine_items(prompts, drafts, target_grids, settings)
    if not items:
        return drafts, None

    total_steps = max(1, int(settings.steps))
    batch_size = max(1, int(settings.batch_size))
    refined_texts = {idx: item.current_answer for idx, item in enumerate(items)}
    prompt_debug: List[str] | None = [""] * len(prompts) if settings.debug else None

    has_targets = any(item.target_grid is not None for item in items)

    for step in range(1, total_steps + 1):
        t_eff = total_steps - step + 1
        p_nominal = _SCR_mask_prob_train_aligned(t_eff, total_steps, settings.min_mask_pct, settings.max_mask_pct, settings.schedule)
        prompts_step = [
            _build_denoise_prompt(item, tokenizer, p_nominal, t_eff, settings) for item in items
        ]
        max_tokens = max(item.dyn_max_new for item in items) if items else settings.max_gen_tokens_default
        try:
            primary_outputs = _batched_generate(
                model,
                tokenizer,
                device,
                prompts_step,
                generation_kwargs,
                max_new_tokens=max_tokens,
                max_input_length=settings.max_input_length,
                batch_size=batch_size,
            )
        except Exception:
            return drafts, prompt_debug

        retry_indices: List[int] = []
        step_accepts = 0
        step_changes = 0
        step_pixel_changes = 0
        step_pixel_improvement = 0
        for idx, item in enumerate(items):
            candidate_text = primary_outputs[idx] if idx < len(primary_outputs) else ""
            accepted, changed, diff_pixels, improvement = _update_item_with_candidate(item, candidate_text, settings, step)
            if accepted:
                refined_texts[idx] = item.current_answer
                step_accepts += 1
                if changed:
                    step_changes += 1
                step_pixel_changes += diff_pixels
                if has_targets:
                    step_pixel_improvement += improvement
                if prompt_debug is not None and item_is_primary[idx]:
                    prompt_debug[item_to_prompt[idx]] = prompts_step[idx]
            else:
                retry_indices.append(idx)

        if not retry_indices:
            if settings.debug:
                print(
                    f"[Refine SCR] step {step}/{total_steps}: accepted {step_accepts}/{len(items)} "
                    f"(changed {step_changes}, retries 0)"
                )
            continue

        p_retry = max(settings.retry_p_floor, p_nominal * settings.retry_p_factor)
        retry_prompts = [
            _build_denoise_prompt(items[idx], tokenizer, p_retry, t_eff, settings) for idx in retry_indices
        ]
        try:
            retry_outputs = _batched_generate(
                model,
                tokenizer,
                device,
                retry_prompts,
                generation_kwargs,
                max_new_tokens=max_tokens,
                max_input_length=settings.max_input_length,
                batch_size=batch_size,
            )
        except Exception:
            retry_outputs = []

        retry_success = 0
        retry_changes = 0
        for local_idx, item_idx in enumerate(retry_indices):
            retry_text = retry_outputs[local_idx] if local_idx < len(retry_outputs) else ""
            accepted, changed, diff_pixels, improvement = _update_item_with_candidate(items[item_idx], retry_text, settings, step)
            if accepted:
                refined_texts[item_idx] = items[item_idx].current_answer
                retry_success += 1
                if changed:
                    retry_changes += 1
                step_pixel_changes += diff_pixels
                if has_targets:
                    step_pixel_improvement += improvement
                if prompt_debug is not None and item_is_primary[item_idx]:
                    prompt_debug[item_to_prompt[item_idx]] = retry_prompts[local_idx]

        if settings.debug:
            total_accepts = step_accepts + retry_success
            total_changes = step_changes + retry_changes
            total_items = len(items)
            msg = (
                f"[Refine SCR] step {step}/{total_steps}: accepted {total_accepts}/{total_items} "
                f"(changed {total_changes}, retries {len(retry_indices)}, retry_success {retry_success}); "
                f"pixel_delta={step_pixel_changes}"
            )
            if has_targets:
                msg += f", net_improved={step_pixel_improvement}"
            print(msg)

    # Merge refined outputs back into original drafts
    merged: List[List[str]] = []
    for prompt_idx, outputs in enumerate(drafts):
        if not outputs:
            merged.append(outputs)
            continue
        limit = min(settings.top_k, len(outputs))
        updated = list(outputs)
        for cand_idx in range(limit):
            item_index = index_map.get((prompt_idx, cand_idx))
            if item_index is None:
                continue
            updated[cand_idx] = refined_texts.get(item_index, outputs[cand_idx])
        merged.append(updated)
    return merged, prompt_debug


def grids_to_texts(grids: List[List[List[int]]]) -> List[str]:
    result = []
    for grid in grids:
        if not is_grid(grid):
            result.append("")
            continue
        prefix = output_prefix(grid)
        result.append(f"{prefix}{grid_to_string(grid)}")
    return result


def refine_grid_predictions(
    model,
    tokenizer,
    device,
    prompts: List[str],
    grid_candidates: List[List[List[int]]],
    *,
    settings: SpanCorruptionRefineSettings,
    generation_kwargs: Dict[str, Any],
) -> Tuple[List[List[List[int]]], Dict[str, Any]]:
    drafts = [grids_to_texts(cands) for cands in grid_candidates]
    refined_texts, _ = refine_span_corruption_batch(
        model,
        tokenizer,
        device,
        prompts,
        drafts,
        settings=settings,
        generation_kwargs=generation_kwargs,
    )

    refined_grids: List[List[List[int]]] = []
    total_added = 0
    for prompt_idx, refined in enumerate(refined_texts):
        converted: List[List[int]] = []
        for text in refined:
            grid = output_to_grid(text)
            if is_grid(grid):
                converted.append(grid)
        total_added += sum(1 for g in converted if g not in grid_candidates[prompt_idx])
        refined_grids.append(converted)

    stats = {
        "tasks": len(refined_grids),
        "refined_predictions": total_added,
    }
    return refined_grids, stats


def build_scr_training_example(
    prompt: str,
    target: str,
    tokenizer,
    settings: SpanCorruptionRefineSettings,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[str, str] | None:
    rng = rng or np.random.default_rng()
    answer_text, grid_val, parsed = _parse_model_output(target)
    if not parsed or grid_val is None:
        return None

    header_hint, body_only, has_hdr = split_header_and_body(answer_text)
    base_body = body_only if has_hdr else answer_text
    prompt_clean = prompt.strip()

    # sample step from 1..steps
    step_idx = int(rng.integers(1, max(2, settings.steps + 1)))
    t_eff = settings.steps - step_idx + 1
    mask_prob = _SCR_mask_prob_train_aligned(
        t_eff,
        settings.steps,
        settings.min_mask_pct,
        settings.max_mask_pct,
        settings.schedule,
    )

    corrupted_body = span_corrupt_text_tokenlevel(
        base_body,
        tokenizer,
        settings.mean_span_len,
        mask_prob,
        rng=rng,
    )
    if settings.protect_header and has_hdr:
        corrupted = f"{header_hint} {corrupted_body}".strip()
    else:
        corrupted = corrupted_body

    if settings.use_time_tag:
        tag = f"{settings.timestep_prefix}{t_eff:03d} p={mask_prob:.3f}:"
        refine_prompt = f"{tag} {prompt_clean} {corrupted}".strip()
    else:
        refine_prompt = f"{prompt_clean} {corrupted}".strip()

    target_text = _build_answer_from_grid(grid_val, header_hint if has_hdr else "")
    return refine_prompt, target_text


__all__ = [
    "SpanCorruptionRefineSettings",
    "refine_span_corruption_batch",
    "refine_grid_predictions",
    "grids_to_texts",
    "span_corrupt_text_tokenlevel",
    "build_scr_training_example",
]
