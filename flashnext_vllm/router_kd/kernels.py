"""Gated-DeltaNet kernel profiles for router KD, switchable at runtime (research/router_kd_feasibility_20261022.md section 1).

transformers binds ``torch_chunk_gated_delta_rule`` / ``causal_conv1d_fn`` / ``causal_conv1d_update`` at import time to fla /
causal_conv1d when those packages import, else to its PyTorch reference.  The decoder layers look the names up in the module namespace at
call time, so swapping the module attributes switches the kernels of an already-loaded model:

* ``native``          whatever transformers bound at import (fla 0.5.2 + Triton on the GH200 when installed; FlashQLA if ``flash_qla`` is
                      installed and ``FLA_FLASH_QLA`` is not 0);
* ``torch``           the exact PyTorch references (``inspect.unwrap`` of the decorated functions);
* ``torch_segmented`` the PyTorch gated-delta recurrence in checkpointed segments (state carried, nothing detached; exact, bounded backward
                      memory), the ARC-2 / train_flashnext_sft port.

``describe()`` reports what is bound, for the gate-0 record.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
from typing import Any

NAMES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")
_ORIGINAL: dict[str, Any] = {}


def _module():
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m  # noqa: PLC0415

    return m


def _remember() -> None:
    m = _module()
    for name in NAMES:
        _ORIGINAL.setdefault(name, getattr(m, name))


def reference(name: str):
    """The PyTorch reference behind a decorated transformers function."""
    _remember()
    return inspect.unwrap(_ORIGINAL[name])


def segmented_gated_delta(orig, segment_tokens: int = 2048, chunk_override: int | None = None):
    """``orig`` (the PyTorch chunked recurrence) in checkpointed segments of ``segment_tokens``; exact math, the recurrent state carried
    between segments with gradient (same as scripts/train_flashnext_sft.segmented_gated_delta).  ``chunk_override`` replaces the caller's
    ``chunk_size`` (64): the same recurrence with fewer, larger steps of its sequential scan (10-28: the scan's ~5 small ops per 64-token
    chunk made the trainer launch-bound, GPU ~46% busy)."""
    import torch  # noqa: PLC0415
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    def segmented(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
                  **kw):
        chunk_size = int(chunk_override or chunk_size)
        seg = max(chunk_size, (int(segment_tokens) // chunk_size) * chunk_size)

        def block(qq, kk, vv, gg, bb, st):
            return orig(qq, kk, vv, gg, bb, chunk_size=chunk_size, initial_state=st, output_final_state=True,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

        outs, st = [], initial_state
        for s0 in range(0, query.shape[1], seg):
            sl = slice(s0, s0 + seg)
            args = (query[:, sl], key[:, sl], value[:, sl], g[:, sl], beta[:, sl], st)
            o, st = checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else block(*args)
            outs.append(o)
        return torch.cat(outs, dim=1), (st if output_final_state else None)

    return segmented


def set_profile(profile: str, *, segment_tokens: int = 2048, gdn_chunk: int | None = None) -> dict[str, Any]:
    """Switch the module-level kernels; returns :func:`describe`."""
    _remember()
    m = _module()
    if profile == "native":
        for name in NAMES:
            setattr(m, name, _ORIGINAL[name])
    elif profile in ("torch", "torch_segmented"):
        for name in NAMES:
            setattr(m, name, reference(name))
        if profile == "torch_segmented":
            m.torch_chunk_gated_delta_rule = segmented_gated_delta(reference("torch_chunk_gated_delta_rule"), segment_tokens, gdn_chunk)
    else:
        raise ValueError(f"unknown kernel profile {profile!r}")
    return describe(profile)


def _bound(fn) -> str:
    """'fla' / 'causal_conv1d' / 'torch' for a (possibly decorated) transformers function."""
    target = fn
    closure = getattr(fn, "__closure__", None) or ()
    for cell in closure:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if callable(val) and getattr(val, "__module__", "") and not getattr(val, "__module__", "").startswith("transformers"):
            target = val
    mod = getattr(target, "__module__", "") or ""
    return "torch" if not mod or mod.startswith("transformers") else mod.split(".")[0]


def describe(profile: str | None = None) -> dict[str, Any]:
    _remember()
    m = _module()
    out: dict[str, Any] = {"profile": profile, "bound": {}, "fla_installed": importlib.util.find_spec("fla") is not None,
                           "flash_qla_installed": importlib.util.find_spec("flash_qla") is not None,
                           "causal_conv1d_installed": importlib.util.find_spec("causal_conv1d") is not None,
                           "FLA_FLASH_QLA": os.environ.get("FLA_FLASH_QLA")}
    for name in NAMES:
        fn = getattr(m, name)
        out["bound"][name] = "segmented_torch" if getattr(fn, "__name__", "") == "segmented" else _bound(fn)
    try:
        import fla  # noqa: PLC0415

        out["fla_version"] = getattr(fla, "__version__", None)
    except Exception:  # noqa: BLE001 - optional
        out["fla_version"] = None
    try:
        import triton  # noqa: PLC0415

        out["triton_version"] = triton.__version__
    except Exception:  # noqa: BLE001
        out["triton_version"] = None
    return out
