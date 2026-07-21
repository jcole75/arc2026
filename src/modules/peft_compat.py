"""Compatibility helpers for PEFT adapter loading."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys


def disable_incompatible_torchao_for_peft() -> bool:
    """Make PEFT treat incompatible TorchAO installs as unavailable.

    Some Kaggle images ship a TorchAO package that is importable but too old
    for the PEFT version in the same environment.  PEFT's optional TorchAO LoRA
    dispatcher raises during ordinary non-TorchAO adapter injection when it
    probes that package.  In that case, patch the dispatcher probe to return
    False so PEFT falls through to the standard LoRA module path.
    """
    try:
        import peft.import_utils as peft_import_utils  # type: ignore
    except Exception:
        return False

    is_available = getattr(peft_import_utils, "is_torchao_available", None)
    if not callable(is_available):
        return False

    try:
        is_available()
        return False
    except ImportError as exc:
        reason = str(exc)
    except Exception:
        return False

    def _torchao_unavailable() -> bool:
        return False

    try:
        cache_clear = getattr(is_available, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    except Exception:
        pass

    patched = False
    try:
        peft_import_utils.is_torchao_available = _torchao_unavailable  # type: ignore[attr-defined]
        patched = True
    except Exception:
        pass

    for module_name in (
        "peft.tuners.lora.torchao",
        "peft.tuners.lora.model",
    ):
        module = sys.modules.get(module_name)
        if module is None:
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
        if hasattr(module, "is_torchao_available"):
            try:
                setattr(module, "is_torchao_available", _torchao_unavailable)
                patched = True
            except Exception:
                pass

    if patched:
        try:
            torchao_version = importlib.metadata.version("torchao")
        except Exception:
            torchao_version = "unknown"
        print(
            "Disabled PEFT TorchAO LoRA dispatcher because installed torchao "
            f"({torchao_version}) is incompatible: {reason}",
            flush=True,
        )
    return patched
