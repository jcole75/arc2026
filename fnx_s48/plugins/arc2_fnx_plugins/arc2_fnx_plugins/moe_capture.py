"""MoE block input / output capture for Qwen4Exp on stock vLLM 0.30 (ARC2_FNX_MOE_CAPTURE=<dir>).

The data for router + shared-expert repair after expert pruning (arc2vllm/repair_moe.py): what each MoE block sees
and returns on the model's own text. Wraps Qwen3NextSparseMoeBlock.forward (Qwen4Exp's MoE block subclasses it):
  - per forward, one random subset of the real tokens (fraction ARC2_FNX_MOE_CAPTURE_FRAC, default 0.05) is drawn at
    the first MoE layer and the same rows are kept at every layer, so a captured token has its input at all 48 layers;
  - the block input rows are copied before the stock forward (the fused MoE may reuse its input buffer), the output
    rows after it, both as bf16 on the host;
  - forwards without attention metadata (memory profiling, dummy runs) and CUDA-graph captures are skipped, so run
    the server with --enforce-eager; rows past num_actual_tokens (padding) are never drawn.
Only global rank 0 writes. Under TP > 1 the input is replicated on every rank; the output is recorded as the block
returns it on rank 0 (meta.json records the TP size, so a consumer can tell whether it is the full sum).

Splits as the routing capture: <dir>/split.txt names the current split, re-read at the first MoE layer of every
forward ("off", missing or empty: capture nothing). On a change every layer's buffer is flushed. Files:
  <dir>/<split>/L{layer:02d}_{part:05d}.pt = {"x": bf16 [m, H], "y": bf16 [m, H]}
("y" only for the splits in ARC2_FNX_MOE_CAPTURE_Y, default "heldout": the outputs serve as a forward check, and the
inputs alone are 5 KiB per token and layer) written when a layer's buffer reaches ARC2_FNX_MOE_CAPTURE_FLUSH rows (8192); at most ARC2_FNX_MOE_CAPTURE_MAX rows per
layer and split are kept (262144). A driver flushes a split by switching to the next one (or "off") and sending one
short request.
"""
from __future__ import annotations

import json
import os
import random

import torch

from .routing_capture import _actual_tokens

_INSTALLED = False


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


class _Capture:
    """Rows stay on the GPU (async index_select) until a layer has GPU_ROWS of them, then move to the host in one copy,
    so a decode step costs no host sync; the row draw uses only host-side counts (no nonzero(), no host->device copy
    of indices)."""

    GPU_ROWS = 256  # per layer: at most ~2.6 MB of rows waiting on the GPU, x and y

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.frac = float(os.environ.get("ARC2_FNX_MOE_CAPTURE_FRAC", "0.05"))
        self.flush_rows = int(os.environ.get("ARC2_FNX_MOE_CAPTURE_FLUSH", "8192"))
        self.max_rows = int(os.environ.get("ARC2_FNX_MOE_CAPTURE_MAX", "262144"))
        self.y_splits = set(os.environ.get("ARC2_FNX_MOE_CAPTURE_Y", "heldout").split(","))
        self.split_file = os.path.join(out_dir, "split.txt")
        self.split, self.split_mtime = "off", None
        self.rng = random.Random(int(os.environ.get("ARC2_FNX_MOE_CAPTURE_SEED", "0")))
        self.first_layer = None
        self.rows = None  # device index tensor of the rows drawn for the current forward
        self.m = 0  # its length (host side)
        self.pending: dict[int, torch.Tensor] = {}  # layer -> input rows of the forward in flight (GPU)
        self.reset()

    def reset(self):
        self.gpu: dict[int, list[tuple[torch.Tensor, torch.Tensor | None]]] = {}
        self.gpu_count: dict[int, int] = {}
        self.buf: dict[int, list[tuple[torch.Tensor, torch.Tensor | None]]] = {}
        self.count: dict[int, int] = {}
        self.kept: dict[int, int] = {}
        self.parts: dict[int, int] = {}

    def _check_split(self):
        try:
            mtime = os.stat(self.split_file).st_mtime_ns
        except OSError:
            return
        if mtime == self.split_mtime:
            return
        self.split_mtime = mtime
        with open(self.split_file) as fh:
            new = fh.read().strip() or "off"
        if new != self.split:
            self.flush_all()
            self.split = new
            self.reset()
            if new != "off":
                os.makedirs(os.path.join(self.out_dir, new), exist_ok=True)
                meta = {"split": new, "frac": self.frac,
                        "tp": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1}
                with open(os.path.join(self.out_dir, new, "meta.json"), "w") as fh:
                    json.dump(meta, fh)

    def before(self, layer: int, x: torch.Tensor):
        """At the first MoE layer: re-read the split, draw this forward's rows. Every layer: take its input rows."""
        if self.first_layer is None or layer < self.first_layer:
            self.first_layer = layer
        if layer == self.first_layer:
            self._check_split()
            self.rows, self.m = None, 0
            n = _actual_tokens()
            if self.split != "off" and n:
                n = min(n, x.shape[0])
                want = n * self.frac
                m = int(want) + (self.rng.random() < want - int(want))
                if m:
                    self.rows, self.m = torch.randperm(n, device=x.device)[:m], m
        room = self.max_rows - self.kept.get(layer, 0)
        if self.rows is not None and room > 0:
            self.pending[layer] = x.reshape(-1, x.shape[-1]).index_select(0, self.rows[:room]).to(torch.bfloat16)

    def after(self, layer: int, y: torch.Tensor):
        xs = self.pending.pop(layer, None)
        if xs is None:
            return
        ys = None
        if self.split in self.y_splits:
            ys = y.reshape(-1, y.shape[-1]).index_select(0, self.rows[:xs.shape[0]]).to(torch.bfloat16)
        k = min(self.m, self.max_rows - self.kept.get(layer, 0))
        self.kept[layer] = self.kept.get(layer, 0) + k
        self.gpu.setdefault(layer, []).append((xs, ys))
        self.gpu_count[layer] = self.gpu_count.get(layer, 0) + k
        if self.gpu_count[layer] >= self.GPU_ROWS or self.kept[layer] >= self.max_rows:
            self._to_host(layer)

    def _to_host(self, layer: int):
        parts = self.gpu.pop(layer, [])
        self.gpu_count[layer] = 0
        if not parts:
            return
        xs = torch.cat([p[0] for p in parts]).cpu()
        ys = torch.cat([p[1] for p in parts]).cpu() if parts[0][1] is not None else None
        self.buf.setdefault(layer, []).append((xs, ys))
        self.count[layer] = self.count.get(layer, 0) + xs.shape[0]
        if self.count[layer] >= self.flush_rows or self.kept[layer] >= self.max_rows:
            self.flush(layer)

    def flush(self, layer: int):
        parts = self.buf.pop(layer, [])
        self.count[layer] = 0
        if not parts or self.split == "off":
            return
        k = self.parts.get(layer, 0)
        self.parts[layer] = k + 1
        path = os.path.join(self.out_dir, self.split, f"L{layer:02d}_{k:05d}.pt")
        part = {"x": torch.cat([p[0] for p in parts])}
        if parts[0][1] is not None:
            part["y"] = torch.cat([p[1] for p in parts])
        torch.save(part, path + ".part")
        os.replace(path + ".part", path)

    def flush_all(self):
        for layer in list(self.gpu):
            self._to_host(layer)
        for layer in list(self.buf):
            self.flush(layer)


def install(out_dir: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
    from vllm.model_executor.models.utils import extract_layer_index

    cap = _Capture(out_dir)
    stock_init, stock_forward = Qwen3NextSparseMoeBlock.__init__, Qwen3NextSparseMoeBlock.forward

    def __init__(self, *args, prefix: str = "", **kwargs):  # tag each target-model MoE block with its layer index
        stock_init(self, *args, prefix=prefix, **kwargs)
        self._arc2_layer = -1
        if prefix and "mtp" not in prefix:
            try:
                self._arc2_layer = extract_layer_index(prefix)
            except (AssertionError, ValueError):
                pass

    def forward(self, hidden_states, *args, **kwargs):
        layer = getattr(self, "_arc2_layer", -1)
        live = layer >= 0 and _rank() == 0 and not (torch.cuda.is_available()
                                                    and torch.cuda.is_current_stream_capturing())
        if live:
            cap.before(layer, hidden_states)
        out = stock_forward(self, hidden_states, *args, **kwargs)
        if live:
            cap.after(layer, out)
        return out

    Qwen3NextSparseMoeBlock.__init__ = __init__
    Qwen3NextSparseMoeBlock.forward = forward
    _CAP["cap"] = cap
    _INSTALLED = True


_CAP: dict = {}
