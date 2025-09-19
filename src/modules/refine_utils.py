"""Shared utilities for refine-style prompts across training and inference.

These helpers ensure that causal language models and seq2seq models use the
same prompt formatting and detection heuristics when working with Refiner data.
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

REFINE_SEP = "|||"
REFINE_KEYWORD = "refine:"
DRAFT_OPEN = "<<<DRAFT>>>"
DRAFT_CLOSE = "<<<END_DRAFT>>>"
FINAL_KEYWORD = "final:"
REFINE_GRID_PREFIX = "refine-grid:"
STATE_START = "<<<STATE>>>"
STATE_END = "<<<END_STATE>>>"
DEFAULT_CAUSAL_OUTPUT_LABEL = "Output:"


def looks_like_refine_prompt(prompt: str | None) -> bool:
    """Heuristic detection for Refiner-style prompts (matches legacy logic)."""
    if not isinstance(prompt, str):
        return False
    return (
        REFINE_KEYWORD in prompt
        and DRAFT_OPEN in prompt
        and FINAL_KEYWORD in prompt
    )


def looks_like_grid_state_refine_prompt(prompt: str | None) -> bool:
    """Detect Mode-B grid repair prompts."""
    if not isinstance(prompt, str):
        return False
    return (
        REFINE_GRID_PREFIX in prompt
        and STATE_START in prompt
        and FINAL_KEYWORD in prompt
    )


def compute_refine_flags(prompts: Iterable[str | None]) -> List[int]:
    """Return 1 for prompts that look like Refiner prompts, else 0."""
    return [
        1 if (looks_like_refine_prompt(prompt) or looks_like_grid_state_refine_prompt(prompt)) else 0
        for prompt in prompts
    ]


def build_refine_prompt(base_prompt: str, draft: str) -> str:
    """Construct the canonical refine prompt from a base prompt and draft."""
    base = (base_prompt or "").rstrip()
    return (
        f"{base} {REFINE_SEP}  {REFINE_KEYWORD} "
        f"{DRAFT_OPEN} {draft} {DRAFT_CLOSE} {FINAL_KEYWORD}"
    )


def build_grid_state_refine_prompt(base_prompt: str, grid_state: str, height: int, width: int) -> str:
    """Construct Mode-B (grid-state) refine prompt."""
    base = (base_prompt or "").rstrip()
    return (
        f"{base} {REFINE_SEP} {REFINE_GRID_PREFIX}"
        f" rows={height} cols={width}"
        f" {STATE_START} {grid_state} {STATE_END} {FINAL_KEYWORD}"
    )


def prepare_causal_prompt_with_target(
    prompt: str,
    target: str,
    *,
    output_label: str = DEFAULT_CAUSAL_OUTPUT_LABEL,
) -> Tuple[str, str, bool]:
    """Prepare combined prompt/target pair for causal LM fine-tuning.

    Returns a tuple of (combined_text, prompt_with_template, is_refine).
    - combined_text is what should be tokenized as input/labels.
    - prompt_with_template is the prefix whose tokens should be masked.
    - is_refine indicates whether refine formatting was detected.
    """
    prompt_text = prompt if isinstance(prompt, str) else ("" if prompt is None else str(prompt))
    target_text = target if isinstance(target, str) else ("" if target is None else str(target))

    is_refine = looks_like_refine_prompt(prompt_text) or looks_like_grid_state_refine_prompt(prompt_text)
    if is_refine:
        prompt_with_template = prompt_text.rstrip()
        if not prompt_with_template.endswith(" "):
            prompt_with_template += " "
        combined_text = f"{prompt_with_template}{target_text}"
    else:
        prompt_with_template = f"{prompt_text} {output_label}"
        combined_text = f"{prompt_with_template} {target_text}"

    return combined_text, prompt_with_template, is_refine


__all__ = [
    "REFINE_SEP",
    "REFINE_KEYWORD",
    "DRAFT_OPEN",
    "DRAFT_CLOSE",
    "FINAL_KEYWORD",
    "REFINE_GRID_PREFIX",
    "STATE_START",
    "STATE_END",
    "DEFAULT_CAUSAL_OUTPUT_LABEL",
    "looks_like_refine_prompt",
    "looks_like_grid_state_refine_prompt",
    "compute_refine_flags",
    "build_refine_prompt",
    "build_grid_state_refine_prompt",
    "prepare_causal_prompt_with_target",
]
