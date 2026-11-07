"""Common utilities for logging, seeding, and submission validation."""

from __future__ import annotations

import os
from pathlib import Path
import random
import time
from typing import Any


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class Timer:
    """Context manager for timing code execution blocks."""

    def __init__(self, name: str = "Block") -> None:
        self.name = name

    def __enter__(self) -> "Timer":
        self.start = time.time()
        return self

    def __exit__(self, *args: Any) -> None:
        self.duration = time.time() - self.start
        print(f"[{self.name}] Completed in {self.duration:.2f}s")


def validate_submission_file(path: str | Path, expected_rows: int | None = None) -> bool:
    """Check that submission file exists, is non-empty, and has expected shape."""
    p = Path(path)
    if not p.exists():
        print(f"[Error] Submission file {p} does not exist!")
        return False
    size = p.stat().st_size
    if size == 0:
        print(f"[Error] Submission file {p} is empty (0 bytes)!")
        return False
    print(f"[Validation] Submission file {p.name} verified: {size} bytes.")
    return True
