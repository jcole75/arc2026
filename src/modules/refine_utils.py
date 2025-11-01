"""Shared utilities for refine-style prompts across training and inference.

These helpers ensure that causal language models and seq2seq models use the
same prompt formatting and detection heuristics when working with Refiner data.
"""

from __future__ import annotations

from collections.abc import Iterable


REFINE_SEP = "|||"
REFINE_KEYWORD = "refine:"
DRAFT_OPEN = "<<<DRAFT>>>"
DRAFT_CLOSE = "<<<END_DRAFT>>>"
FINAL_KEYWORD = "final:"
DEFAULT_CAUSAL_OUTPUT_LABEL = "Output:"


_OUTPUT_LABEL_OVERRIDE: str | None = None


def set_default_output_label(label: str | None) -> None:
    """Override the default causal output label used for prompt construction."""
    global _OUTPUT_LABEL_OVERRIDE
    if label is None:
        _OUTPUT_LABEL_OVERRIDE = None
    else:
        _OUTPUT_LABEL_OVERRIDE = str(label)


def _current_output_label() -> str:
    return DEFAULT_CAUSAL_OUTPUT_LABEL if _OUTPUT_LABEL_OVERRIDE is None else _OUTPUT_LABEL_OVERRIDE


def _normalize_prefix(prefix: str | None) -> str:
    return str(prefix or "")


def ensure_general_prompt_prefix(prompt: str | None, general_prefix: str, refine_prefix: str = "") -> str:
    """Ensure prompts include the general prefix unless they already start with the refine prefix."""
    text = "" if prompt is None else str(prompt)
    general = _normalize_prefix(general_prefix)
    refine = _normalize_prefix(refine_prefix)
    if not general:
        return text
    if text.startswith(general) or (refine and text.startswith(refine)):
        return text
    return f"{general}{text}"


def ensure_refine_prompt_prefix(prompt: str | None, general_prefix: str, refine_prefix: str) -> str:
    """Swap any general prefix for the refine prefix (or add if missing)."""
    text = "" if prompt is None else str(prompt)
    general = _normalize_prefix(general_prefix)
    refine = _normalize_prefix(refine_prefix) or general
    if general and text.startswith(general):
        text = text[len(general) :]
    if refine and not text.startswith(refine):
        text = f"{refine}{text}"
    return text


def looks_like_refine_prompt(prompt: str | None) -> bool:
    """Heuristic detection for Refiner-style prompts (matches legacy logic)."""
    if not isinstance(prompt, str):
        return False
    if REFINE_KEYWORD in prompt and DRAFT_OPEN in prompt and FINAL_KEYWORD in prompt:
        return True

    prompt_lower = prompt.lower()
    return (
        "|||" in prompt_lower
        and "refine_answer:" in prompt_lower
        and FINAL_KEYWORD in prompt_lower
        and "<extra_id_" in prompt_lower
    ) or (
        "diff_t=" in prompt_lower
        and "<extra_id_" in prompt_lower
        and "toutput1" in prompt_lower
    )


def compute_refine_flags(prompts: Iterable[str | None]) -> list[int]:
    """Return 1 for prompts that look like Refiner prompts, else 0."""
    return [1 if looks_like_refine_prompt(prompt) else 0 for prompt in prompts]


def build_refine_prompt(base_prompt: str, draft: str) -> str:
    """Construct the canonical refine prompt from a base prompt and draft."""
    base = (base_prompt or "").rstrip()
    return f"{base} {REFINE_SEP}  {REFINE_KEYWORD} {DRAFT_OPEN} {draft} {DRAFT_CLOSE} {FINAL_KEYWORD}"


def prepare_causal_prompt_with_target(
    prompt: str,
    target: str,
    *,
    output_label: str | None = None,
) -> tuple[str, str, bool]:
    """Prepare combined prompt/target pair for causal LM fine-tuning.

    Returns a tuple of (combined_text, prompt_with_template, is_refine).
    - combined_text is what should be tokenized as input/labels.
    - prompt_with_template is the prefix whose tokens should be masked.
    - is_refine indicates whether refine formatting was detected.
    """
    prompt_text = prompt if isinstance(prompt, str) else ("" if prompt is None else str(prompt))
    target_text = target if isinstance(target, str) else ("" if target is None else str(target))

    is_refine = looks_like_refine_prompt(prompt_text)
    label = output_label if output_label is not None else _current_output_label()

    if is_refine:
        prompt_with_template = prompt_text.rstrip()
        if not prompt_with_template.endswith(" "):
            prompt_with_template += " "
        combined_text = f"{prompt_with_template}{target_text}"
    else:
        prompt_with_template = f"{prompt_text} {label}".rstrip()
        if not label or not label.strip():
            needs_newline = not prompt_with_template.endswith("\n")
            if needs_newline:
                prompt_with_template = f"{prompt_with_template}\n"
            separator = ""
        else:
            separator = "" if label.endswith("\n") else " "
        combined_text = f"{prompt_with_template}{separator}{target_text}" if target_text else prompt_with_template

    return combined_text, prompt_with_template, is_refine


__all__ = [
    "DEFAULT_CAUSAL_OUTPUT_LABEL",
    "DRAFT_CLOSE",
    "DRAFT_OPEN",
    "FINAL_KEYWORD",
    "REFINE_KEYWORD",
    "REFINE_SEP",
    "build_refine_prompt",
    "compute_refine_flags",
    "ensure_general_prompt_prefix",
    "ensure_refine_prompt_prefix",
    "looks_like_refine_prompt",
    "prepare_causal_prompt_with_target",
    "set_default_output_label",
]
