"""Path utility helpers to avoid circular imports."""

import os
from pathlib import Path

def clean_model_basename(path: str | None) -> str:
    """Extract a clean and descriptive model basename from a file path.

    This handles nested/generic paths like '/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1'
    by looking backwards at path components and ignoring purely numeric/generic directories.
    """
    if not path:
        return ""
    p = Path(path)
    parts = list(p.parts)
    skip_set = {
        "transformers", "bfloat16", "float16", "fp16", "bf16",
        "checkpoint", "variables", "model", "models", "default",
        "unsloth", "pytorch", "keras", "tensorflow", "huggingface"
    }
    for part in reversed(parts):
        if part and part.strip() not in {"", "/", "\\"} and not part.isdigit() and part.lower() not in skip_set:
            return part
    return p.name
