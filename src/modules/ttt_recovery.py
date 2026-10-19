"""Failure classification and device guards for GPU-required TTT runs.

These helpers deliberately avoid substring checks for short tokens such as
``inf``. Error reports commonly contain words like ``inference`` and
``information``; treating those as non-finite numerical failures can make a
driver failure take the wrong recovery path.
"""

from __future__ import annotations

import re
from typing import Any


_OOM_PATTERNS = (
    re.compile(r"\bout\s+of\s+memory\b", re.IGNORECASE),
    re.compile(r"\boutofmemoryerror\b", re.IGNORECASE),
    re.compile(r"\bcuda\s+out\s+of\s+memory\b", re.IGNORECASE),
    re.compile(r"\boom\b", re.IGNORECASE),
    re.compile(r"cublas_status_alloc_failed", re.IGNORECASE),
    re.compile(r"cusparse_status_alloc_failed", re.IGNORECASE),
    re.compile(r"cudnn_status_alloc_failed", re.IGNORECASE),
    re.compile(r"memory\s+allocation", re.IGNORECASE),
    re.compile(r"cannot\s+allocate\s+memory", re.IGNORECASE),
)

_NONFINITE_PATTERNS = (
    re.compile(r"\bnon[\s-]*finite\b", re.IGNORECASE),
    re.compile(r"\b(?:nan|infinity)\b", re.IGNORECASE),
    re.compile(r"\b(?:loss|logits?|grad(?:ient)?s?|weights?)\b[^\n]{0,100}\binf\b", re.IGNORECASE),
)

_CUDA_DEVICE_PATTERNS = (
    re.compile(r"\bcuda\s+(?:error|initiali[sz]ation|unknown)\b", re.IGNORECASE),
    re.compile(r"\bcuda\b[^\n]{0,160}\b(?:unspecified launch failure|unknown error|illegal memory access)\b", re.IGNORECASE),
    re.compile(r"\bacceleratorerror\b", re.IGNORECASE),
    re.compile(r"unable to determine the device handle", re.IGNORECASE),
    re.compile(r"\b(?:gpu|device)\b[^\n]{0,80}\b(?:lost|unavailable|reset|fell off)\b", re.IGNORECASE),
    re.compile(r"\bnvidia\b[^\n]{0,80}\bxid\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bxid\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:driver|nvidia)\b[^\n]{0,100}\b(?:error|failed|reset|unavailable|shutting down)\b", re.IGNORECASE),
    re.compile(r"device[- ]side assert", re.IGNORECASE),
    re.compile(r"no kernel image is available", re.IGNORECASE),
    re.compile(r"system not yet initialized", re.IGNORECASE),
    re.compile(r"\bcuda\b[^\n]{0,100}\b(?:not available|unavailable)\b", re.IGNORECASE),
)


def _exception_text(exc: BaseException) -> str:
    """Return an exception and its chained causes as searchable text."""

    parts: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(type(current).__name__)
        parts.append(str(current))
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def _matches(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return whether an exception is an allocation OOM eligible for backoff."""

    return _matches(_OOM_PATTERNS, _exception_text(exc))


def is_nonfinite_ttt_error(exc: BaseException) -> bool:
    """Return whether a numerical failure is eligible for a precision retry.

    The orchestrator calls this predicate directly. Device failures and OOMs
    must win even if their embedded training log also contains NaN diagnostics.
    """

    return (not is_cuda_oom_error(exc) and not is_cuda_device_failure(exc)
            and _matches(_NONFINITE_PATTERNS, _exception_text(exc)))


def is_cuda_device_failure(exc: BaseException) -> bool:
    """Return whether an exception indicates a lost or unusable CUDA device."""

    text = _exception_text(exc)
    return not is_cuda_oom_error(exc) and _matches(_CUDA_DEVICE_PATTERNS, text)


def classify_ttt_failure(exc: BaseException) -> str:
    """Classify a TTT failure for recovery routing.

    ``oom`` is kept separate from ``device`` because allocation backoff is a
    valid recovery. A CUDA driver/device failure must propagate and cannot be
    retried as CPU training.
    """

    if is_cuda_oom_error(exc):
        return "oom"
    if is_cuda_device_failure(exc):
        return "device"
    if is_nonfinite_ttt_error(exc):
        return "nonfinite"
    return "other"


def cuda_training_device_status(cuda: Any) -> tuple[bool, str]:
    """Check that a CUDA module exposes at least one usable device."""

    if cuda is None:
        return False, "PyTorch CUDA support is unavailable"
    availability_check = getattr(cuda, "is_available", None)
    if callable(availability_check):
        try:
            if not bool(availability_check()):
                return False, "torch.cuda.is_available() returned False"
        except Exception as exc:  # pragma: no cover - exercised through guard
            return False, f"CUDA availability check failed: {exc}"
    elif not callable(getattr(cuda, "device_count", None)):
        return False, "CUDA availability and device count checks are unavailable"
    try:
        count = int(cuda.device_count())
    except Exception as exc:  # pragma: no cover - exercised through guard
        return False, f"CUDA device count check failed: {exc}"
    if count <= 0:
        return False, "torch.cuda.device_count() returned 0"
    return True, ""


def require_cuda_training_device(cuda: Any) -> None:
    """Raise instead of silently allowing a GPU-required run onto CPU."""

    available, reason = cuda_training_device_status(cuda)
    if not available:
        raise RuntimeError(f"CUDA training unavailable: {reason}")
